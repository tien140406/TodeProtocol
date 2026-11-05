"""Score the deterministic router (datamate/direct.py) on a split with answers; no LLM calls.

usage: uv run python scripts/eval_direct.py data/train [--wrong] [--readme]
Profiles come from .cache/profiles/ (scripts/build_profiles.py), or with --readme from the README (no LLM). Prints coverage and accuracy per shop.
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from datamate.direct import route
from datamate.loader import load_cached
from datamate.profile import normalize_profile, validate_profile
from datamate.readme_profile import readme_profile
from datamate.sales import Sales
from datamate.scorer import score_one


def main(split: Path, show_wrong: bool = False, readme: bool = False) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    qs = [json.loads(x) for x in open(split / "questions.jsonl", encoding="utf-8")]
    gold = {j["id"]: j for j in map(json.loads, open(split / "answers.jsonl", encoding="utf-8"))}
    shops, sales, per = {}, {}, defaultdict(Counter)
    for q in qs:
        b = q["business_id"]
        if b not in shops:
            biz = load_cached(split / "data" / b, Path(".cache/businesses"))
            if readme:
                prof = readme_profile(biz)
                prof = normalize_profile(prof, biz) if prof else None
                probs = validate_profile(prof, biz) if prof else ["README"]
                if probs:
                    print("NO_PROFILE", b, probs[:3])
                prof = None if probs else prof
            else:
                f = Path(".cache/profiles") / f"{b}.json"
                saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
                prof = saved.get("profile") if not saved.get("problems") else None  # as in production: LLM path only
            shops[b] = (biz, prof)
        biz, prof = shops[b]
        if not prof:
            per[b]["no_profile"] += 1
            continue
        as_of = date.fromisoformat(q["as_of_date"])
        try:
            if b not in sales:
                sales[b] = Sales({k: t.df for k, t in biz.tables.items()}, prof, as_of)
            pred = route(q["question"], as_of, sales[b].at(as_of))
        except Exception as e:  # a broken profile must not hide the rest of the report
            per[b]["error"] += 1
            if show_wrong:
                print("ERR", b, q["id"], type(e).__name__, e)
            continue
        if pred is None:
            per[b]["declined"] += 1
            continue
        s = score_one(pred, gold[q["id"]])
        per[b]["right" if s > 0 else "wrong"] += 1
        if s <= 0 and show_wrong:
            print("WRONG", b, q["id"], q["question"], "| pred", pred["answer"], "| gold", gold[q["id"]]["answer"])
    tot = sum(per.values(), Counter())
    for b in sorted(per):
        print(b, dict(per[b]))
    n = tot["right"] + tot["wrong"]
    print(f"TOTAL {dict(tot)} | answered {n}/{len(qs)} | precision {tot['right'] / max(n, 1):.1%} "
          f"| PA contribution {(tot['right'] - tot['wrong']) / len(qs):+.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--wrong" in sys.argv, "--readme" in sys.argv)
