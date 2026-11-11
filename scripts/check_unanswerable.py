"""Rule flags vs gold unanswerable (answer null) on a split with answers; profiles from .cache/profiles.

usage: python scripts/check_unanswerable.py data/train
"""
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from datamate.loader import load_cached
from datamate.sales import Sales
from datamate.unanswerable import capability_flags, unanswerable_flags


def main(split: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    qs = [json.loads(l) for l in open(split / "questions.jsonl", encoding="utf-8")]
    gold = {j["id"]: j for j in map(json.loads, open(split / "answers.jsonl", encoding="utf-8"))}
    shops, c = {}, Counter()
    for q in qs:
        b = q["business_id"]
        if b not in shops:
            biz = load_cached(split / "data" / b, Path(".cache/businesses"))
            f = Path(".cache/profiles") / f"{b}.json"
            saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            prof = saved.get("profile") if saved and not saved.get("problems") else None
            try:
                s = Sales({k: t.df for k, t in biz.tables.items()}, prof, date(2026, 1, 1)) if prof else None
            except Exception:  # noqa: BLE001 - a broken profile: README rules only
                s = None
            shops[b] = (biz, s)
        biz, s = shops[b]
        as_of = date.fromisoformat(q["as_of_date"])
        fl = unanswerable_flags(q["question"], as_of, biz) + capability_flags(q["question"], s.at(as_of) if s else None)
        null = gold[q["id"]]["answer"] is None
        c[(null, bool(fl))] += 1
        if null and not fl:
            print("MISS", b, q["question"])
        if fl and not null:
            print("FALSE", b, fl, q["question"])
    print(f"caught {c[(True, True)]}/{c[(True, True)] + c[(True, False)]} unanswerable, false flags {c[(False, True)]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
