"""Offline estimate: replace an earlier eval's answers with the deterministic path where it answers, rescore.

usage: uv run python scripts/rescore_with_direct.py data/train result/eval_v8
"""
import json
import sys
from datetime import date
from pathlib import Path

from datamate.direct import route
from datamate.loader import load_cached
from datamate.sales import Sales
from datamate.scorer import score_one


def main(split: Path, run: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    qs = {j["id"]: j for j in map(json.loads, open(split / "questions.jsonl", encoding="utf-8"))}
    gold = {j["id"]: j for j in map(json.loads, open(split / "answers.jsonl", encoding="utf-8"))}
    sub = [json.loads(x) for x in open(run / "submission.jsonl", encoding="utf-8")]
    sales, old, new, routed = {}, 0, 0, 0
    for row in sub:
        q = qs[row["id"]]
        b, as_of = q["business_id"], date.fromisoformat(q["as_of_date"])
        if b not in sales:
            saved = json.loads((Path(".cache/profiles") / f"{b}.json").read_text(encoding="utf-8"))
            biz = load_cached(split / "data" / b, Path(".cache/businesses"))
            sales[b] = None if saved["problems"] else Sales({k: t.df for k, t in biz.tables.items()}, saved["profile"], as_of)
        d = route(q["question"], as_of, sales[b].at(as_of)) if sales[b] else None
        s_old = score_one(row, gold[row["id"]])
        s_new = score_one(d, gold[row["id"]]) if d else s_old
        routed += d is not None
        old, new = old + s_old, new + s_new
    n = len(sub)
    print(f"{run.name}: {n} q, routed {routed} | PA before {old / n:+.3f} -> with direct path {new / n:+.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
