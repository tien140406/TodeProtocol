"""Submission from the deterministic path only: router, then router on the corrector's fix; everything else abstains.

Used to measure the deterministic path on a split without answers (one leaderboard submission), no LLM needed
except the profiles already cached by an earlier datamate.run on that split.
usage: uv run python scripts/submit_direct.py data/public_test result/public_direct_v5 [http://127.0.0.1:8080/v1]
With an LLM url, questions still abstained go through the structured rewrite step (template + slots).
"""
import json
import os
import sys
import warnings
from collections import Counter
from datetime import date
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

from datamate import corrector
from datamate.answer_format import format_answer
from datamate.audit import repair
from datamate.direct import route
from datamate.linking import link_entities, normalize_question, shop_words
from datamate.llm import LLM, candidate_seed
from datamate.rewrite import agreed, rewrite_answers
from datamate.unanswerable import capability_flags, unanswerable_flags
from datamate.loader import cache_path, load_cached, profile_path
from datamate.profile import _readme_first, normalize_profile, validate_profile
from datamate.qtype import guess_type
from datamate.vnlang import unknown_words

CACHE = Path(".cache/businesses")
WORKERS = int(os.environ.get("DATAMATE_WORKERS", "4"))  # concurrent LLM requests (llama.cpp: 4, vLLM: 32-64)


def shop(split: Path, b: str):
    d = split / "data" / b
    biz = load_cached(d, CACHE)
    p = _readme_first(biz, date.today())  # as in production: the README profile first, the cached LLM one otherwise
    if p is None:
        f = profile_path(cache_path(d, CACHE))
        saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        p = normalize_profile(saved["profile"], biz) if saved.get("profile") else None
        p = None if p is None or validate_profile(p, biz) else p
    return biz, (repair(p, biz, date.today())[0] if p else None)  # audited against the shop's own data


def main(split: Path, out: Path, rewrite_url: str | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    out.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(x) for x in open(split / "questions.jsonl", encoding="utf-8")]
    shops, c, rows, later = {}, Counter(), [], []
    for i, q in enumerate(qs, 1):
        b = q["business_id"]
        if b not in shops:
            shops[b] = shop(split, b)
        biz, s = shops[b]
        final, how, text = {"type": "abstain"}, "abstain", q["question"]
        if s is not None:
            as_of = date.fromisoformat(q["as_of_date"])
            try:
                r = route(q["question"], as_of, s.at(as_of))
                how = "direct" if r else how
                words = shop_words(biz)
                if r is None and corrector.available() and unknown_words(q["question"], words):
                    fixed = corrector.correct(normalize_question(q["question"], words), words)
                    text = fixed
                    r2 = route(fixed, as_of, s.at(as_of)) if fixed != q["question"] else None
                    if r2 is not None and r2["type"] == guess_type(q["question"]):
                        r, how = r2, "corrected"
                if r is not None:
                    final = format_answer(r["type"], r["answer"]) or {"type": "abstain"}
                elif unanswerable_flags(q["question"], as_of, biz) or capability_flags(q["question"], s.at(as_of)):
                    # the rules: 48/48 right on train
                    final, how = {"type": "unanswerable"}, "unanswerable"
            except Exception:  # one bad question must not stop the file
                final, how = {"type": "abstain"}, "error"
        c[how] += 1
        rows.append({"id": q["id"], **final})
        if how == "abstain" and s is not None and rewrite_url:  # flagged ones are 'unanswerable' already
            later.append((len(rows) - 1, q, text))
        if i % 100 == 0:
            print(f"{i}/{len(qs)} {dict(c)}", flush=True)
    if later:  # the router's file alone first: its score against the full file splits the errors by branch
        (out.parent / (out.name + "_router")).mkdir(parents=True, exist_ok=True)
        (out.parent / (out.name + "_router") / "submission.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if later:  # the LLM picks a template for what the router could not read (same guards as datamate.run)
        llm = LLM(rewrite_url, "qwen")

        def one(item):
            i, q, text = item
            biz, s = shops[q["business_id"]]
            as_of = date.fromisoformat(q["as_of_date"])
            try:
                outs = rewrite_answers(text, as_of, s.at(as_of), llm, link_entities(q["question"], biz),
                                       candidate_seed(q["id"], 99), votes=1)
            except Exception:
                outs = [(None, None)]
            return i, outs

        single = list(rows)  # the same run with one vote: comparing the two files measures the votes
        with ThreadPoolExecutor(WORKERS) as ex:
            for n, (i, outs) in enumerate(ex.map(one, later), 1):
                for target, ans, key in ((rows, agreed(outs), "rewrite"), (single, outs[0][0], "rewrite_1vote")):
                    if ans is not None and ans["type"] == guess_type(qs[i]["question"]):
                        target[i] = {"id": rows[i]["id"],
                                     **(format_answer(ans["type"], ans["answer"]) or {"type": "abstain"})}
                        c[key] += target[i]["type"] != "abstain"
                if n % 50 == 0:
                    print(f"rewrite {n}/{len(later)} {dict(c)}", flush=True)
        alt = out.parent / (out.name + "_1vote")
        alt.mkdir(parents=True, exist_ok=True)
        (alt / "submission.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in single),
                                              encoding="utf-8")
    (out / "submission.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    print("done", dict(c))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
