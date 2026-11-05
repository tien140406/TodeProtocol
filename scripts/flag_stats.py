"""Precision of each unanswerable flag on a split with answers.

usage: uv run python scripts/flag_stats.py data/train
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from datamate.loader import load_cached
from datamate.unanswerable import unanswerable_flags


def main(split: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    gold = {}
    with open(split / "answers.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            gold[a["id"]] = a["type"] == "unanswerable"
    with open(split / "questions.jsonl", encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    hit, miss = Counter(), Counter()
    examples = defaultdict(list)
    biz = {}
    for q in qs:
        b = biz.get(q["business_id"]) or biz.setdefault(q["business_id"], load_cached(split / "data" / q["business_id"], Path(".cache/businesses")))
        for fl in unanswerable_flags(q["question"], date.fromisoformat(q["as_of_date"]), b):
            key = fl.split(":")[0] if fl.startswith("missing") else fl
            for k in {fl, key}:
                (hit if gold[q["id"]] else miss)[k] += 1
            if not gold[q["id"]] and len(examples[fl]) < 4:
                examples[fl].append(f'{q["business_id"]} | {q["question"]}')
    n_un = sum(gold.values())
    print(f"unanswerable: {n_un} / {len(gold)}")
    for k in sorted(set(hit) | set(miss)):
        tp, fp = hit[k], miss[k]
        print(f"{k:24s} tp={tp:3d} fp={fp:3d} precision={tp / (tp + fp):.2f}")
    print("\nfalse positives (sample):")
    for k, ex in examples.items():
        for e in ex:
            print(f"  [{k}] {e}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
