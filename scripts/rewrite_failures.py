"""Why the rewrite step leaves a question unanswered: counts per reason, per question kind and per template.

Runs on the questions the router declines (and the unanswerable rules do not flag). Reasons, in pipeline order:
bad_json, no_template (the model answered template 0), render (a slot missing or a choice not offered),
guard (_same_question refused), route_none (the router could not read the rewritten sentence),
type_mismatch, answered. With answers (train) the answered ones are scored too; without (public) only counts
are printed, never a question.
usage: uv run python scripts/rewrite_failures.py data/train [--sample 300] [--base-url http://127.0.0.1:8080/v1]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from submit_direct import shop  # noqa: E402  (same profile path as the submission: README first, audited)

from datamate.direct import route  # noqa: E402
from datamate.gate import kind  # noqa: E402
from datamate.linking import link_entities  # noqa: E402
from datamate.llm import LLM, candidate_seed  # noqa: E402
from datamate.qtype import guess_type  # noqa: E402
from datamate.rewrite import _shop_values, _structured_prompt, guard_reason, render  # noqa: E402
from datamate.scorer import score_one  # noqa: E402
from datamate.unanswerable import unanswerable_flags  # noqa: E402


def classify(q, as_of, sales, llm, hits, seed):
    msgs = [{"role": "system", "content": _structured_prompt()},
            {"role": "user", "content": f"{_shop_values(sales, hits)}\nCâu hỏi: {q}".strip()}]
    out = llm.complete(msgs, seed=seed, temperature=0.0, max_tokens=160)
    m = re.search(r"\{.*\}", out, re.S)
    try:
        j = json.loads(m[0]) if m else None
    except json.JSONDecodeError:
        j = None
    if not isinstance(j, dict):
        return "bad_json", None, None, None
    try:
        no = int(j.get("mau") or 0)
    except (TypeError, ValueError):
        return "bad_json", None, None, None
    if not no:
        return "no_template", 0, None, None
    r = render(no, j.get("o") or {})
    if not r:
        return "render", no, None, None
    why = guard_reason(q, r, as_of, hits)
    if why:
        ans = route(r, as_of, sales)  # what the refused rewrite would have answered (scored on train)
        return f"guard:{why.split(':')[0]}", no, ans if ans is not None and ans["type"] == guess_type(q) else None, r
    ans = route(r, as_of, sales)
    if ans is None:
        return "route_none", no, None, r
    if ans["type"] != guess_type(q):
        return "type_mismatch", no, None, r
    return "answered", no, ans, r


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--questions", type=Path, help="other questions file (noisy train copies); default: split's")
    ap.add_argument("--show", default="", help="with answers: print the questions whose reason starts with this")
    a = ap.parse_args()
    qs = [json.loads(x) for x in open(a.questions or a.split / "questions.jsonl", encoding="utf-8")]
    gold_f = a.split / "answers.jsonl"
    gold = {j["id"]: j for j in map(json.loads, open(gold_f, encoding="utf-8"))} if gold_f.exists() else None
    shops, todo = {}, []
    for q in qs:
        b = q["business_id"]
        if b not in shops:
            shops[b] = shop(a.split, b)
        biz, s = shops[b]
        as_of = date.fromisoformat(q["as_of_date"])
        if s is None or unanswerable_flags(q["question"], as_of, biz):
            continue
        if route(q["question"], as_of, s.at(as_of)) is None:
            todo.append(q)
    if a.sample:
        random.Random(0).shuffle(todo)
        todo = todo[:a.sample]
    llm = LLM(a.base_url, "qwen")

    def one(q):
        biz, s = shops[q["business_id"]]
        as_of = date.fromisoformat(q["as_of_date"])
        try:
            return q, *classify(q["question"], as_of, s.at(as_of), llm, link_entities(q["question"], biz),
                                candidate_seed(q["id"], 99))
        except Exception as e:
            return q, f"error:{type(e).__name__}", None, None, None

    reasons, by_kind, by_tpl = Counter(), Counter(), Counter()
    with ThreadPoolExecutor(4) as ex:
        for q, why, no, ans, r in ex.map(one, todo):
            k = kind(q["question"]) or "-"
            if gold and ans is not None:  # answered, or what a refused rewrite would have answered
                why += "_right" if score_one(ans, gold[q["id"]]) > 0 else "_wrong"
            reasons[why] += 1
            if gold and a.show and why.startswith(a.show):  # train only: never print public questions
                print("SHOW", why, "|", q["question"], "| ->", r, "|", ans and ans["answer"], "| gold", gold[q["id"]]["answer"])
            by_kind[(k, why)] += 1
            if no:
                by_tpl[(no, why)] += 1
    print(f"{len(todo)} router-declined questions")
    for why, n in reasons.most_common():
        print(f"  {why:16s} {n}")
    print("by kind (kind, reason): count")
    for (k, why), n in sorted(by_kind.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {k:10s} {why:16s} {n}")
    print("by template (template, reason): count")
    for (no, why), n in sorted(by_tpl.items(), key=lambda x: (x[0][0], x[0][1])):
        print(f"  {no:3d} {why:16s} {n}")


if __name__ == "__main__":
    main()
