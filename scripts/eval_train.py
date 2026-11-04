"""Run the agent on a stratified sample of a split with answers and score it.

usage: uv run python scripts/eval_train.py --split data/train --sample 300 --seed 0 --n 1 \
         --base-url http://127.0.0.1:8080/v1 --model qwen --out result/eval_v0
"""
import argparse
import dataclasses
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from datamate.agent import Context
from datamate.fewshot import load_bank
from datamate.llm import LLM
from datamate.run import solve as run_solve
from datamate.loader import cache_path, load_all, profile_path
from datamate.profile import shop_sales
from datamate.scorer import score_file

CACHE = Path(".cache/businesses")


def stratified(qs: list[dict], k: int, seed: int) -> list[dict]:
    by = defaultdict(list)
    for q in qs:
        by[q["business_id"]].append(q)
    rng = random.Random(seed)
    pools = [rng.sample(by[b], len(by[b])) for b in sorted(by)]
    rng.shuffle(pools)
    out = []
    while len(out) < k and any(pools):  # round-robin over shops: exact k, spread evenly
        for p in pools:
            if p and len(out) < k:
                out.append(p.pop())
    return sorted(out, key=lambda q: (q["business_id"], q["id"]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--workers", type=int, default=4)  # = llama-server --parallel
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--fewshot", type=Path, default=Path("fewshot/bank.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="keep questions already in --out, run the rest")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(l) for l in open(a.split / "questions.jsonl", encoding="utf-8")]
    sample = stratified(qs, a.sample, a.seed) if a.sample else qs
    rulebook = (a.split / "rulebook.md").read_text(encoding="utf-8")
    shops = sorted({q["business_id"] for q in sample})
    loaded = load_all([a.split / "data" / b for b in shops], CACHE)
    ctxs = {b: Context(loaded[b], cache_path(a.split / "data" / b, CACHE), a.split / "calendar.csv", rulebook) for b in shops}
    llm = LLM(a.base_url, a.model)
    for b in shops:  # same deterministic path as the submission (profiles cached like run.main does)
        s, probs = shop_sales(ctxs[b].business, llm, profile_path(ctxs[b].pkl), date.today())
        ctxs[b] = dataclasses.replace(ctxs[b], sales=s)
        print(f"profile {b}: {'OK' if s is not None else ' | '.join(probs)}", flush=True)
    bank = load_bank(a.fewshot)

    def solve(q):
        try:  # same path as the submission pipeline (decide() included), N candidates
            sub, log = run_solve(q, ctxs[q["business_id"]], llm, a.n, bank, exclude_own_shop=True)  # no own-shop few-shots
            log["question"] = q["question"]
        except Exception as e:  # one bad question must not stop the run
            sub, log = {"type": "abstain"}, {"id": q["id"], "error": repr(e)}
        return {"id": q["id"], **sub}, log

    t0 = time.time()
    done = set()
    if a.resume and (a.out / "submission.jsonl").exists():  # keep finished questions, run only the rest
        def whole(path):  # complete JSON lines only: a killed run may leave half a line
            out = []
            for line in open(path, encoding="utf-8"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    break
            return out
        subs, logs = whole(a.out / "submission.jsonl"), whole(a.out / "log.jsonl")
        n = min(len(subs), len(logs))
        for path, rows in (("submission.jsonl", subs[:n]), ("log.jsonl", logs[:n])):
            (a.out / path).write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows),
                                      encoding="utf-8")
        done = {s["id"] for s in subs[:n]}
        print(f"resume: {len(done)} finished", flush=True)
    mode = "a" if done else "w"
    todo = [q for q in sample if q["id"] not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(a.out / "submission.jsonl", mode, encoding="utf-8") as fs, \
            open(a.out / "log.jsonl", mode, encoding="utf-8") as fl:
        for i, (sub, log) in enumerate(ex.map(solve, todo), len(done) + 1):
            fs.write(json.dumps(sub, ensure_ascii=False) + "\n")
            fl.write(json.dumps(log, ensure_ascii=False, default=str) + "\n")
            fs.flush(), fl.flush()
            if i % 10 == 0:
                print(f"{i}/{len(sample)}  {time.time() - t0:.0f}s", flush=True)
    ids = {q["id"] for q in sample}
    with open(a.split / "answers.jsonl", encoding="utf-8") as f, open(a.out / "answers_subset.jsonl", "w", encoding="utf-8") as g:
        for line in f:
            if json.loads(line)["id"] in ids:
                g.write(line)
    r = score_file(a.out / "submission.jsonl", a.out / "answers_subset.jsonl", a.split / "questions.jsonl")
    (a.out / "score.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"PA={r['pa']:.4f} on {r['n']} questions ({a.split}, sample={a.sample}, seed={a.seed}, model={a.model}, N={a.n})"
          f"  total {time.time() - t0:.0f}s")
    for t, v in sorted(r["by_type"].items()):
        print(f"  {t:12s} n={v['n']:4d} correct={v['correct']:4d} wrong={v['wrong']:4d} abstain={v['abstain']:4d}")
    pa = {b: (v["correct"] - v["wrong"]) / v["n"] for b, v in r["by_business"].items()}
    folds = [[pa[b] for i, b in enumerate(sorted(pa)) if i % 3 == k] for k in range(3)]  # 3 shop folds, as in the plan
    se = ((1 - r["pa"] ** 2) / r["n"]) ** 0.5  # scores in {-1, 0, 1}: variance <= 1 - PA^2
    print(f"  PA standard error ~{se:.3f} (n={r['n']}); folds: " + ", ".join(f"{sum(f) / len(f):.3f}" for f in folds if f))
    print("  per shop: " + ", ".join(f"{b}={v:+.2f}" for b, v in sorted(pa.items())))


if __name__ == "__main__":
    main()
