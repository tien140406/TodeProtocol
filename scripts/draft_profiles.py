"""Draft fresh LLM profiles for every shop of a split (no cache) and diff them against a reference profile dir.

usage: python scripts/draft_profiles.py SPLIT OUT.jsonl [--ref .cache/businesses/profiles] [--base-url URL] [--shops a,b]
"""
import argparse
import glob
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from datamate.llm import LLM
from datamate.loader import load_business
from datamate.profile import _readme_first, build_profile, draft_profiles, repair

ROLES = ("lines", "orders", "date", "status", "returns", "customer", "staff", "payment", "units")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"), ap.add_argument("out")
    ap.add_argument("--ref", default=".cache/businesses/profiles")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--shops", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true",
                    help="draft with the LLM even when the README gives the profile; the README profile is the reference")
    a = ap.parse_args()
    llm = LLM(a.base_url, "qwen")
    dirs = [d for d in sorted(Path(a.split, "data").iterdir()) if not a.shops or d.name in a.shops.split(",")]

    def one(d):
        b = load_business(d)
        as_of = date(2026, 6, 30)
        readme = _readme_first(b, as_of)
        if readme is not None and not a.force:
            return None
        if a.force:  # as on the scorer: 5 drafts, voted
            if readme is None:
                return None
            prof, probs = draft_profiles(b, llm, as_of)
            refp = readme
        else:
            prof, probs = build_profile(b, llm)
            ref = sorted(glob.glob(f"{a.ref}/{d.name}-*.json"))
            refp = json.load(open(ref[0], encoding="utf-8"))["profile"] if ref else {}
        s, rep, rprobs = repair(prof, b, as_of) if prof and not probs else (None, prof, probs)
        diff = {k: {"new": (rep or {}).get(k), "ref": refp.get(k)} for k in ROLES if (rep or {}).get(k) != refp.get(k)}
        return {"shop": d.name, "usable": s is not None, "problems": rprobs, "diff": diff, "profile": rep}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for r in ex.map(one, dirs) if r]
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(r["shop"], "usable" if r["usable"] else "REJECTED", "| differs:", list(r["diff"]), "|", r["problems"][:2])


if __name__ == "__main__":
    main()
