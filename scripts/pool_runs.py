"""Pooled vote of several runs of one split (datamate.pool) from result dirs on the laptop.

usage: python scripts/pool_runs.py SPLIT OUT.jsonl RUN_DIR [RUN_DIR ...] [--agree 0.67]
"""
import argparse
import json
from pathlib import Path

from datamate.pool import AGREE, pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path), ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--agree", type=float, default=AGREE)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.split / "questions.jsonl", encoding="utf-8")]
    changed = pool(qs, a.runs, a.out, a.agree)
    answered = sum(json.loads(l)["type"] != "abstain" for l in open(a.out, encoding="utf-8"))
    print(f"{a.out}: answered {answered}, changed vs first run {changed}")


if __name__ == "__main__":
    main()
