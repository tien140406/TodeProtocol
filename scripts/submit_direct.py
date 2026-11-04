"""Submission from the deterministic path only: router, then router on the corrector's fix; everything else abstains.

Used to measure the deterministic path on a split without answers (one leaderboard submission), no LLM needed
except the profiles already cached by an earlier datamate.run on that split.
usage: uv run python scripts/submit_direct.py data/public_test result/public_direct_v5
"""
import json
import sys
import warnings
from collections import Counter
from datetime import date
from pathlib import Path

from datamate import corrector
from datamate.answer_format import format_answer
from datamate.direct import route
from datamate.linking import normalize_question, shop_words
from datamate.loader import cache_path, load_cached, profile_path
from datamate.profile import normalize_profile, validate_profile
from datamate.qtype import guess_type
from datamate.sales import Sales
from datamate.vnlang import unknown_words

CACHE = Path(".cache/businesses")


def shop(split: Path, b: str):
    d = split / "data" / b
    biz = load_cached(d, CACHE)
    f = profile_path(cache_path(d, CACHE))
    if not f.exists():
        return biz, None
    saved = json.loads(f.read_text(encoding="utf-8"))
    if not saved.get("profile"):
        return biz, None
    p = normalize_profile(saved["profile"], biz)
    if validate_profile(p, biz):
        return biz, None
    try:
        return biz, Sales({k: t.df for k, t in biz.tables.items()}, p, date.today())
    except Exception:
        return biz, None


def main(split: Path, out: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    out.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(x) for x in open(split / "questions.jsonl", encoding="utf-8")]
    shops, c, rows = {}, Counter(), []
    for i, q in enumerate(qs, 1):
        b = q["business_id"]
        if b not in shops:
            shops[b] = shop(split, b)
        biz, s = shops[b]
        final, how = {"type": "abstain"}, "abstain"
        if s is not None:
            as_of = date.fromisoformat(q["as_of_date"])
            try:
                r = route(q["question"], as_of, s.at(as_of))
                how = "direct" if r else how
                words = shop_words(biz)
                if r is None and corrector.available() and unknown_words(q["question"], words):
                    fixed = corrector.correct(normalize_question(q["question"], words), words)
                    r2 = route(fixed, as_of, s.at(as_of)) if fixed != q["question"] else None
                    if r2 is not None and r2["type"] == guess_type(q["question"]):
                        r, how = r2, "corrected"
                if r is not None:
                    final = format_answer(r["type"], r["answer"]) or {"type": "abstain"}
            except Exception:  # one bad question must not stop the file
                final, how = {"type": "abstain"}, "error"
        c[how] += 1
        rows.append({"id": q["id"], **final})
        if i % 100 == 0:
            print(f"{i}/{len(qs)} {dict(c)}", flush=True)
    (out / "submission.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    print("done", dict(c))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
