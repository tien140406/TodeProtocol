"""Pooled vote of several runs of the same split: code-path questions vote on every candidate of every run.

Questions another route answered (library, rewrite, flags, corrected) keep the first run's answer. A question is
answered when the pooled top answer has at least --agree of all pooled candidates and is plausible.
usage: python scripts/pool_runs.py SPLIT OUT.jsonl RUN_DIR [RUN_DIR ...] [--agree 0.75]
"""
import argparse
import json
from pathlib import Path

from datamate.vote import cluster, implausible


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path), ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--agree", type=float, default=0.75)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.split / "questions.jsonl", encoding="utf-8")]
    first = {r["id"]: r for r in map(json.loads, open(a.runs[0] / "submission.jsonl", encoding="utf-8"))}
    changed = answered = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for q in qs:
            logs = [json.loads((r / "logs" / f"{q['id']}.json").read_text(encoding="utf-8")) for r in a.runs]
            row = first[q["id"]]
            if all((lg.get("route") or "code") == "code" for lg in logs):
                answers = [c.get("answer") for lg in logs for c in lg.get("candidates") or []]
                cl = cluster(answers)
                n = sum(1 for x in answers if x is not None)
                if cl and n and cl[0].size / n >= a.agree and cl[0].answer.get("type") not in ("unanswerable", None) \
                        and not implausible(cl[0].answer, q["question"]):
                    new = {"id": q["id"], **cl[0].answer}
                else:
                    new = {"id": q["id"], "type": "abstain"}
                changed += new != row
                row = new
            answered += row.get("type") != "abstain"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{a.out}: answered {answered}, changed vs first run {changed}")


if __name__ == "__main__":
    main()
