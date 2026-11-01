"""Run the agent on a stratified sample of a split with answers and score it.

usage: uv run python scripts/eval_train.py --split data/train --sample 300 --seed 0 --n 1 \
         --base-url http://127.0.0.1:8080/v1 --model qwen --out result/eval_v0
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from datamate.agent import Context, attempt, prepare
from datamate.llm import LLM, candidate_seed
from datamate.loader import cache_path, load_all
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
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(l) for l in open(a.split / "questions.jsonl", encoding="utf-8")]
    sample = stratified(qs, a.sample, a.seed) if a.sample else qs
    rulebook = (a.split / "rulebook.md").read_text(encoding="utf-8")
    shops = sorted({q["business_id"] for q in sample})
    loaded = load_all([a.split / "data" / b for b in shops], CACHE)
    ctxs = {b: Context(loaded[b], cache_path(a.split / "data" / b, CACHE), a.split / "calendar.csv", rulebook) for b in shops}
    llm = LLM(a.base_url, a.model)

    def solve(q):
        as_of = date.fromisoformat(q["as_of_date"])
        try:
            msgs, flags, _ = prepare(q["question"], as_of, ctxs[q["business_id"]])
            c = attempt(q["question"], as_of, ctxs[q["business_id"]], llm, candidate_seed(q["id"], 0), 0.0, msgs)
            sub = c.answer or {"type": "abstain"}
            log = {"id": q["id"], "question": q["question"], "flags": flags, "code": c.code, "raw": c.raw,
                   "error": c.error, "repairs": c.repairs, "seconds": round(c.seconds, 1), "answer": sub}
        except Exception as e:  # one bad question must not stop the run
            sub, log = {"type": "abstain"}, {"id": q["id"], "error": repr(e)}
        return {"id": q["id"], **sub}, log

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(a.out / "submission.jsonl", "w", encoding="utf-8") as fs, \
            open(a.out / "log.jsonl", "w", encoding="utf-8") as fl:
        for i, (sub, log) in enumerate(ex.map(solve, sample), 1):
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
    print(f"PA={r['pa']:.4f} on {r['n']} questions ({a.split}, sample={a.sample}, seed={a.seed}, model={a.model}, N=1)"
          f"  total {time.time() - t0:.0f}s")
    for t, v in sorted(r["by_type"].items()):
        print(f"  {t:12s} n={v['n']:4d} correct={v['correct']:4d} wrong={v['wrong']:4d} abstain={v['abstain']:4d}")


if __name__ == "__main__":
    main()
