"""Precision of the rewrite path (datamate/rewrite.py) on train questions the router declines.

usage: uv run python scripts/eval_rewrite.py data/train --sample 150 --seed 7 [--base-url http://127.0.0.1:8080/v1]
"""
import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from datamate.direct import route
from datamate.linking import link_entities
from datamate.llm import LLM
from datamate.loader import load_cached
from datamate.rewrite import answer_by_rewrite
from datamate.sales import Sales
from datamate.scorer import score_one


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path)
    ap.add_argument("--sample", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--questions", type=Path, help="other questions file (e.g. noisy train copies); default: split's")
    a = ap.parse_args()
    qs = [json.loads(x) for x in open(a.questions or a.split / "questions.jsonl", encoding="utf-8")]
    gold = {j["id"]: j for j in map(json.loads, open(a.split / "answers.jsonl", encoding="utf-8"))}
    shops, todo = {}, []
    for q in qs:
        b = q["business_id"]
        if b not in shops:
            saved = json.loads((Path(".cache/profiles") / f"{b}.json").read_text(encoding="utf-8"))
            biz = load_cached(a.split / "data" / b, Path(".cache/businesses"))
            s = None if saved["problems"] else Sales({k: t.df for k, t in biz.tables.items()}, saved["profile"], date.today())
            shops[b] = (biz, s)
        biz, s = shops[b]
        as_of = date.fromisoformat(q["as_of_date"])
        if s is not None and route(q["question"], as_of, s.at(as_of)) is None:
            todo.append(q)
    random.Random(a.seed).shuffle(todo)
    todo = todo[:a.sample]
    llm = LLM(a.base_url, "qwen")

    def one(q):
        biz, s = shops[q["business_id"]]
        as_of = date.fromisoformat(q["as_of_date"])
        ans, r = answer_by_rewrite(q["question"], as_of, s.at(as_of), llm, link_entities(q["question"], biz))
        return q, ans, r

    c = Counter()
    with ThreadPoolExecutor(4) as ex:
        for q, ans, r in ex.map(one, todo):
            if ans is None:
                c["declined"] += 1
                continue
            sc = score_one(ans, gold[q["id"]])
            c["right" if sc > 0 else "wrong"] += 1
            if sc <= 0:
                print("WRONG", q["id"], q["question"][:90], "| ->", r, "|", ans["answer"], "| gold", gold[q["id"]]["answer"])
    n = c["right"] + c["wrong"]
    print(f"{dict(c)} | answered {n}/{len(todo)} | precision {c['right'] / max(n, 1):.1%}")


if __name__ == "__main__":
    main()
