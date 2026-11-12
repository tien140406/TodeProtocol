"""Few-shot bank entries from TRAIN with the inference model itself: the code path on every train question
(also the ones the library answers), keeping the first generated program whose answer scores correct.

Own-shop examples are hidden while generating. Never point this at public/private test (rules forbid it).
usage: python scripts/bank_from_train.py data/train OUT.jsonl [--base-url URL] [--workers 32] [--n 3] [--limit K]
       hard ones again: ... OUT2.jsonl --missing OUT.jsonl --n 8 --think 8
       merge: python scripts/bank_from_train.py --merge fewshot/bank.jsonl OUT.jsonl > new_bank.jsonl
"""
import argparse
import dataclasses
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from datamate.agent import Context, prepare
from datamate.fewshot import load_bank, select_fewshots
from datamate.linking import normalize_question
from datamate.llm import LLM
from datamate.loader import cache_path, load_all, profile_path
from datamate.profile import shop_sales
from datamate.run import code_path
from datamate.scorer import score_one

CACHE = Path(".cache/businesses")


def merge(old: Path, new: Path) -> None:
    seen, out = set(), sys.stdout
    out.reconfigure(encoding="utf-8")
    for e in load_bank(old) + load_bank(new):
        k = (e["business_id"], e["question_norm"])
        if k not in seen:
            seen.add(k)
            out.write(json.dumps({x: e[x] for x in ("business_id", "question_norm", "code", "type")}, ensure_ascii=False) + "\n")


def main() -> None:
    if sys.argv[1] == "--merge":
        return merge(Path(sys.argv[2]), Path(sys.argv[3]))
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path), ap.add_argument("out", type=Path)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--think", type=int, default=0, help="reasoning candidates when the plain vote is split")
    ap.add_argument("--missing", type=Path, help="only train questions with no entry (by id) in this bank file")
    ap.add_argument("--fewshot", type=Path, default=Path("fewshot/bank.jsonl"))
    a = ap.parse_args()
    assert (a.split / "answers.jsonl").exists(), "train only: the split must have answers.jsonl"
    qs = [json.loads(l) for l in open(a.split / "questions.jsonl", encoding="utf-8")]
    gold = {j["id"]: j for j in map(json.loads, open(a.split / "answers.jsonl", encoding="utf-8"))}
    done_f = Path(str(a.out) + ".done")
    done = set(done_f.read_text(encoding="utf-8").split()) if done_f.exists() else set()
    have = {e.get("id") for e in load_bank(a.missing)} if a.missing else set()
    todo = [q for q in qs if gold[q["id"]]["answer"] is not None and q["id"] not in done and q["id"] not in have]
    todo = sorted(todo, key=lambda q: q["id"])  # ids are hashes: a spread over shops and kinds from the start
    todo = todo[:a.limit] if a.limit else todo
    rulebook = (a.split / "rulebook.md").read_text(encoding="utf-8")
    shops = sorted({q["business_id"] for q in todo})
    loaded = load_all([a.split / "data" / b for b in shops], CACHE)
    llm, bank, lock = LLM(a.base_url, "qwen"), load_bank(a.fewshot), threading.Lock()
    ctxs = {}
    for b in shops:
        ctx = Context(loaded[b], cache_path(a.split / "data" / b, CACHE), a.split / "calendar.csv", rulebook)
        s, _ = shop_sales(ctx.business, llm, profile_path(ctx.pkl), date.today())
        ctxs[b] = dataclasses.replace(ctx, sales=s)
        print("profile", b, "OK" if s is not None else "none", flush=True)

    def one(q):
        b, as_of = q["business_id"], date.fromisoformat(q["as_of_date"])
        entry, failed = None, False
        try:
            ctx = dataclasses.replace(ctxs[b], fewshots=select_fewshots(q["question"], bank, exclude_business=b))
            msgs, flags, hits = prepare(q["question"], as_of, ctx)
            _, log = code_path(q, as_of, ctx, llm, a.n, msgs, flags, hits, agree_min=1.0, gate=False, think=a.think)
            ok = next((c for c in log.get("candidates", []) if c.get("code") and score_one(c.get("answer"), gold[q["id"]]) == 1), None)
            if ok:
                entry = {"id": q["id"], "business_id": b, "question_norm": normalize_question(q["question"]),
                         "code": ok["code"], "type": gold[q["id"]]["type"]}
        except Exception as e:  # noqa: BLE001 - one bad question must not stop the run
            failed = True  # not marked done: a rerun retries it
            print("error", q["id"], repr(e)[:100], flush=True)
        if failed:
            return False
        with lock:
            if entry:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            with open(done_f, "a", encoding="utf-8") as f:
                f.write(q["id"] + "\n")
        return entry is not None

    kept = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, ok in enumerate(ex.map(one, todo), 1):
            kept += ok
            if i % 50 == 0:
                print(f"{i}/{len(todo)} kept {kept}", flush=True)
    print(f"BANK_DONE {kept} entries from {len(todo)} questions")


if __name__ == "__main__":
    main()
