"""Router answers with profiles built from scratch, as on the scorer (README first, else LLM drafts), in a temp cache.

Train (answers.jsonl present): scores router answers. Otherwise compares them with a reference submission.
usage: python scripts/eval_fresh_profiles.py SPLIT [--ref result/public_v17b/submission.jsonl] [--base-url URL] [--wrong]
"""
import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from datamate.direct import route
from datamate.llm import LLM
from datamate.loader import load_cached
from datamate.profile import shop_sales
from datamate.scorer import score_one


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--wrong", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    qs = [json.loads(x) for x in open(a.split / "questions.jsonl", encoding="utf-8")]
    gold_f = a.split / "answers.jsonl"
    gold = {j["id"]: j for j in map(json.loads, open(gold_f, encoding="utf-8"))} if gold_f.exists() else None
    ref = {j["id"]: j for j in map(json.loads, open(a.ref, encoding="utf-8"))} if a.ref else {}
    llm, tmp = LLM(a.base_url, "qwen"), Path(tempfile.mkdtemp())

    def prof(b):
        biz = load_cached(a.split / "data" / b, Path(".cache/businesses"))
        s, probs = shop_sales(biz, llm, tmp / f"{b}.json", date.today())
        src = json.loads((tmp / f"{b}.json").read_text(encoding="utf-8")).get("source")
        print("profile", b, src, "OK" if s is not None else probs[:2], flush=True)
        return b, s

    with ThreadPoolExecutor(a.workers) as ex:
        sales = dict(ex.map(prof, sorted({q["business_id"] for q in qs})))
    per = defaultdict(Counter)
    for q in qs:
        b, s = q["business_id"], sales[q["business_id"]]
        if s is None:
            per[b]["no_profile"] += 1
            continue
        as_of = date.fromisoformat(q["as_of_date"])
        try:
            pred = route(q["question"], as_of, s.at(as_of))
        except Exception:
            per[b]["error"] += 1
            continue
        if pred is None:
            per[b]["declined"] += 1
        elif gold:
            ok = score_one(pred, gold[q["id"]]) > 0
            per[b]["right" if ok else "wrong"] += 1
            if not ok and a.wrong:
                print("WRONG", b, q["question"][:80], "| pred", pred["answer"], "| gold", gold[q["id"]]["answer"])
        else:
            r = ref.get(q["id"], {})
            same = (r.get("type"), json.dumps(r.get("answer"), ensure_ascii=False, sort_keys=True)) == \
                   (pred["type"], json.dumps(pred["answer"], ensure_ascii=False, sort_keys=True))
            per[b]["same_as_ref" if same else ("ref_abstain" if r.get("type") == "abstain" else "differs")] += 1
            if not same and a.wrong:
                print("DIFF", b, q["question"][:80], "| pred", pred["answer"], "| ref", r.get("answer"))
    tot = sum(per.values(), Counter())
    for b in sorted(per):
        print(b, dict(per[b]))
    print("TOTAL", dict(tot))


if __name__ == "__main__":
    main()
