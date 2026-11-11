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
from datamate.profile import _readme_first, build_profile, repair

ROLES = ("lines", "orders", "date", "status", "returns", "customer", "staff", "payment", "units")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"), ap.add_argument("out")
    ap.add_argument("--ref", default=".cache/businesses/profiles")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--shops", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    llm = LLM(a.base_url, "qwen")
    dirs = [d for d in sorted(Path(a.split, "data").iterdir()) if not a.shops or d.name in a.shops.split(",")]

    def one(d):
        b = load_business(d)
        as_of = date(2026, 6, 30)
        if _readme_first(b, as_of) is not None:
            return None
        prof, probs = build_profile(b, llm)
        s, rep, rprobs = repair(prof, b, as_of) if prof and not probs else (None, prof, probs)
        ref = sorted(glob.glob(f"{a.ref}/{d.name}-*.json"))
        refp = json.load(open(ref[0], encoding="utf-8"))["profile"] if ref else {}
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
