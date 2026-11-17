"""The LLM code path on the questions a submission abstains on: precision on train, a probe file on public.

Each abstained question goes through datamate.run.code_path (gating, n candidates, answered only when at least
--agree of them give the same answer). With answers (train) the answered ones are scored; without (public) the
base file plus the code-path answers is written, so its leaderboard score minus the base's measures the path.
usage: uv run python scripts/probe_codepath.py data/public_test result/public_v11/submission.jsonl result/public_v11_code
       uv run python scripts/probe_codepath.py data/train - - --questions .cache/noisy_train.jsonl   (train: scored)
"""
import argparse
import dataclasses
import threading
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from submit_direct import CACHE, shop  # noqa: E402

from datamate.agent import Context, prepare  # noqa: E402
from datamate.direct import route  # noqa: E402
from datamate.fewshot import load_bank, select_fewshots  # noqa: E402
from datamate.llm import LLM  # noqa: E402
from datamate.loader import cache_path  # noqa: E402
from datamate.gate import kind, llm_may_answer  # noqa: E402
from datamate.run import code_path  # noqa: E402
from datamate.scorer import score_one  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path)
    ap.add_argument("base", help="submission whose abstained questions get the code path; '-' = router-declined ones")
    ap.add_argument("out", help="output dir for base + code answers; '-' = none (train)")
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--agree", type=float, default=1.0)
    ap.add_argument("--ids", type=Path, help="only these question ids (one per line), answered or not in the base")
    ap.add_argument("--think", type=int, default=0, help="extra candidates with thinking on (vote like the others)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--no-gate", action="store_true", help="also run the kinds the gate skips (to measure them)")
    ap.add_argument("--log", help="jsonl with each question's kind, vote share and answer")
    ap.add_argument("--workers", type=int, default=4, help="concurrent LLM requests (llama.cpp: 4, vLLM: 32-64)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (same order as a previous run)")
    a = ap.parse_args()
    qs = [json.loads(x) for x in open(a.questions or a.split / "questions.jsonl", encoding="utf-8")]
    gold_f = a.split / "answers.jsonl"
    gold = {j["id"]: j for j in map(json.loads, open(gold_f, encoding="utf-8"))} if gold_f.exists() else None
    rows = [json.loads(x) for x in open(a.base, encoding="utf-8")] if a.base != "-" else None
    base = {r["id"]: r for r in rows} if rows else {}
    rulebook = (a.split / "rulebook.md").read_text(encoding="utf-8") if (a.split / "rulebook.md").exists() else ""
    bank = load_bank(Path("fewshot/bank.jsonl"))
    shops, todo = {}, []
    only = set(a.ids.read_text(encoding="utf-8").split()) if a.ids else None  # --n 0 --think K: extra reasoning votes only
    for q in qs:
        b = q["business_id"]
        if b not in shops:
            biz, s = shop(a.split, b)
            d = a.split / "data" / b
            shops[b] = Context(biz, cache_path(d, CACHE), a.split / "calendar.csv", rulebook, sales=s)
        ctx, as_of = shops[b], date.fromisoformat(q["as_of_date"])
        if only is not None:
            if q["id"] in only:
                todo.append(q)
        elif rows is not None:
            if base.get(q["id"], {}).get("type") == "abstain":
                todo.append(q)
        elif ctx.sales is None or route(q["question"], as_of, ctx.sales.at(as_of)) is None:
            todo.append(q)
    todo = todo[:a.limit] if a.limit else todo
    llm = LLM(a.base_url, "qwen")
    lock = threading.Lock()

    def one(q):
        ctx, as_of = shops[q["business_id"]], date.fromisoformat(q["as_of_date"])
        shots = select_fewshots(q["question"], bank, exclude_business=q["business_id"] if gold else None)
        ctx = dataclasses.replace(ctx, fewshots=shots)
        try:
            msgs, flags, hits = prepare(q["question"], as_of, ctx)
            if flags:
                return q, {"type": "abstain"}, "flagged"
            final, log = code_path(q, as_of, ctx, llm, a.n, msgs, flags, hits, agree_min=a.agree, gate=not a.no_gate,
                                   think=a.think)
            if a.log:  # per question: kind, would-be gated, vote share and winning answer, to set thresholds offline
                with lock:
                    with open(a.log, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"id": q["id"], "kind": kind(q["question"]), "gated": not llm_may_answer(q["question"]),
                                            "final": final, "agree": (log.get("features") or {}).get("agree"),
                                            "n": len(log.get("candidates") or []),
                                            "answers": [c["answer"] for c in log.get("candidates") or []]},
                                           ensure_ascii=False, default=str) + "\n")
            return q, final, log.get("route", "code")
        except Exception as e:
            return q, {"type": "abstain"}, f"error:{type(e).__name__}"

    c = Counter()
    def save():
        if rows is not None and a.out != "-":
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "submission.jsonl").write_text(
                "".join(json.dumps(base[r["id"]], ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    with ThreadPoolExecutor(a.workers) as ex:  # counted as questions finish, so one slow question hides nothing
        for n, fut in enumerate(as_completed([ex.submit(one, q) for q in todo]), 1):
            q, final, how = fut.result()
            answered = final.get("type") not in ("abstain", None)
            c[how if not answered else "answered"] += 1
            if answered and gold:
                c["right" if score_one(final, gold[q["id"]]) > 0 else "wrong"] += 1
            if answered and rows is not None:
                base[q["id"]] = {"id": q["id"], **final}
            if n % 25 == 0:
                print(f"{n}/{len(todo)} {dict(c)}", flush=True)
                save()  # a partial probe file survives an interrupted run
    print(f"{len(todo)} questions through the code path: {dict(c)}")
    if gold and c["answered"]:
        print(f"precision {c['right'] / c['answered']:.1%} on {c['answered']} answered")
    if rows is not None and a.out != "-":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "submission.jsonl").write_text("".join(json.dumps(base[r["id"]], ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
        print("wrote", out / "submission.jsonl")


if __name__ == "__main__":
    main()
