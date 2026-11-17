"""Inference pipeline: questions.jsonl -> submission.jsonl + logs/<id>.json.

usage: python -m datamate.run   (env: DATAMATE_DATA=/data, DATAMATE_RESULT=/result, DATAMATE_LLM_URLS, DATAMATE_MODEL,
                                 DATAMATE_N, DATAMATE_BUDGET_S, DATAMATE_CACHE, DATAMATE_FEWSHOT)
"""
import dataclasses
import hashlib
import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

from datamate.agent import Context, attempt, prepare
from datamate.answer_format import format_answer
from datamate.direct import route
from datamate.gate import kind, llm_may_answer
from datamate import corrector
from datamate.linking import normalize_question, shop_words
from datamate.qtype import guess_type
from datamate.rewrite import answer_by_rewrite
from datamate.vnlang import unknown_words
from datamate.calibrate import Calibrator
from datamate.fewshot import load_bank, select_fewshots
from datamate.llm import LLM, TRACE, candidate_seed, trace_reset
from datamate.loader import cache_path, load_all, profile_path
from datamate.profile import shop_sales
from datamate.rules import library_may_answer
from datamate.vote import cluster, decide, features, implausible

SAMPLE_TEMPERATURE = 0.7
FEWSHOT_K = int(os.environ.get("DATAMATE_FEWSHOT_K", "3"))  # worked examples per prompt
# prompt size the 49152-token context (predict.sh) still leaves a reasoning reply and repair rounds for: ~36k tokens
# at 0.38 token/char (the densest public shop); the longest public prompt with 3 examples is 60.2k chars
PROMPT_CHARS = int(os.environ.get("DATAMATE_PROMPT_CHARS", "95000"))
THINK_TEMPERATURE = 0.6  # Qwen's setting for thinking mode
AGREE_MIN = float(os.environ.get("DATAMATE_AGREE_MIN", "0.75"))  # public: 75-89% answers ~2/3 right, 50-74% lose
THINK = int(os.environ.get("DATAMATE_THINK", "8"))  # thinking candidates on a split vote (v16 0.658 vs 0.650 without)
THINK_MORE = int(os.environ.get("DATAMATE_THINK_MORE", "4"))  # more when still split and abstaining (v17b)
THINK_ROUNDS = int(os.environ.get("DATAMATE_THINK_ROUNDS", "3"))  # rounds of THINK_MORE while still split (public: 8/3 0.696 vs 4/1 0.693)
ADAPTIVE_FIRST = 3
RESERVE_S = 600  # stop starting questions 10 min before the deadline


class Budget:
    """Time watchdog: halve N when the measured cost per candidate no longer fits; 0 = abstain (inside the reserve)."""

    def __init__(self, total_s: float, n_questions: int, n_max: int, clock=time.monotonic,
                 reserve_s: float = RESERVE_S, parallel: int = 1):
        self.clock, self.deadline = clock, clock() + total_s - reserve_s
        self.left, self.n_max, self.parallel = n_questions, n_max, parallel
        self.sec_per_cand: float | None = None
        self.lock = threading.Lock()

    def next_n(self) -> int:
        with self.lock:
            remaining = self.deadline - self.clock()
            if remaining <= 0:
                return 0
            if self.sec_per_cand is None:
                return self.n_max
            per_q = remaining * self.parallel / max(self.left, 1)
            n = self.n_max
            while n > 1 and n * self.sec_per_cand > per_q:
                n //= 2
            return n

    def record(self, n: int, seconds: float) -> None:
        with self.lock:
            self.left -= 1
            if n:
                s = seconds / n
                self.sec_per_cand = s if self.sec_per_cand is None else 0.7 * self.sec_per_cand + 0.3 * s


def solve(q: dict, ctx: Context, llm, n: int, bank: list[dict], calibrator=None,
          exclude_own_shop: bool = False, full_n: int = 8) -> tuple[dict, dict]:
    t0 = time.time()
    as_of = date.fromisoformat(q["as_of_date"])
    shots = select_fewshots(q["question"], bank, FEWSHOT_K, exclude_business=q["business_id"] if exclude_own_shop else None)
    ctx = dataclasses.replace(ctx, fewshots=shots)
    msgs, flags, hits = prepare(q["question"], as_of, ctx)
    while shots and sum(len(m["content"]) for m in msgs) > PROMPT_CHARS:  # a longer rulebook or a bigger shop than seen:
        shots = shots[:-1]                                                # examples go first, the nearest one last
        ctx = dataclasses.replace(ctx, fewshots=shots)
        msgs, flags, hits = prepare(q["question"], as_of, ctx)
    if ctx.sales is not None and not library_may_answer(q["question"], ctx.rulebook):
        # the split's rulebook has a rule on this question that the library was not written against: the model reads it
        return code_path(q, as_of, ctx, llm, n, msgs, flags, hits, calibrator, AGREE_MIN, None, t0,
                         gate=False, think=THINK if n >= full_n else 0, think_more=THINK_MORE if n >= full_n else 0)
    direct = route(q["question"], as_of, ctx.sales.at(as_of)) if ctx.sales is not None else None
    if direct:  # question the rulebook library answers exactly: no LLM call
        final = format_answer(direct["type"], direct["answer"]) or {"type": "abstain"}
        return final, {"id": q["id"], "final": final, "route": "direct", "seconds": round(time.time() - t0, 2)}
    rewritten, corrected = None, q["question"]
    if ctx.sales is not None and corrector.available() and unknown_words(q["question"], shop_words(ctx.business)):
        # words our tables cannot read: the error-correction model replaces only non-words ('mik' -> 'mình')
        corrected = corrector.correct(normalize_question(q["question"], shop_words(ctx.business)), shop_words(ctx.business))
        fixed = route(corrected, as_of, ctx.sales.at(as_of)) if corrected != q["question"] else None
        if fixed and fixed["type"] == guess_type(q["question"]):
            final = format_answer(fixed["type"], fixed["answer"]) or {"type": "abstain"}
            return final, {"id": q["id"], "final": final, "route": "corrected", "corrected": corrected,
                           "seconds": round(time.time() - t0, 2)}
    if ctx.sales is not None and flags:  # rule flags and no library answer: unanswerable (48/48 right on train)
        final = {"type": "unanswerable", "reason": ", ".join(flags)}
        return final, {"id": q["id"], "final": final, "route": "flags", "seconds": round(time.time() - t0, 2)}
    think = THINK if n >= full_n else 0  # short on time: no reasoning samples
    if ctx.sales is not None:  # LLM rewrites the question into a phrasing the library answers
        ans, rewritten = answer_by_rewrite(corrected, as_of, ctx.sales.at(as_of), llm, hits,
                                           candidate_seed(q["id"], 99))
        if ans and ans["type"] == guess_type(q["question"]):
            final = format_answer(ans["type"], ans["answer"]) or {"type": "abstain"}
            # one rewrite vote, checked by the code path: dropped when its candidates agree on something else (v17b)
            _, check = code_path(q, as_of, ctx, llm, n, msgs, flags, hits, None, AGREE_MIN, rewritten, t0,
                                 gate=False, think=think)
            win, share = (check["clusters"] or [{}])[0].get("answer"), check["features"]["agree"]
            if win is not None and share >= AGREE_MIN and final["type"] != "abstain" and len(cluster([win, final])) > 1:
                final = {"type": "abstain"}
            return final, {"id": q["id"], "final": final, "route": "rewrite", "rewritten": rewritten,
                           "check": {"answer": win, "agree": share}, "seconds": round(time.time() - t0, 2)}
    return code_path(q, as_of, ctx, llm, n, msgs, flags, hits, calibrator, AGREE_MIN, rewritten, t0,
                     gate=False, think=think, think_more=THINK_MORE if think else 0)


def code_path(q: dict, as_of: date, ctx: Context, llm, n: int, msgs, flags, hits, calibrator=None,
              agree_min: float = AGREE_MIN, rewritten: str | None = None, t0: float | None = None,
              gate: bool = True, think: int = 0, think_more: int = 0) -> tuple[dict, dict]:
    """The LLM writes code against the tables: n candidates, answered only when enough of them agree."""
    t0 = time.time() if t0 is None else t0
    if gate and not flags and not llm_may_answer(q["question"]):  # kinds the code path gets wrong more often than right
        final = {"type": "abstain"}
        return final, {"id": q["id"], "final": final, "route": "gated", "kind": kind(q["question"]),
                       "rewritten": rewritten, "seconds": round(time.time() - t0, 2)}

    def run(i):
        return attempt(q["question"], as_of, ctx, llm, candidate_seed(q["id"], i), 0.0 if i == 0 else SAMPLE_TEMPERATURE, msgs)

    # adaptive self-consistency: greedy + 2 samples; only a split vote pays for the remaining candidates
    cands = [run(i) for i in range(min(ADAPTIVE_FIRST, n))]
    first = cluster([c.answer for c in cands])
    if n > len(cands) and not (len(first) == 1 and first[0].size == len(cands)):
        cands += [run(i) for i in range(len(cands), n)]
    plain = cluster([c.answer for c in cands])
    if think and not (len(plain) == 1 and plain[0].size == len(cands)):
        # reasoning samples only for a split vote (a unanimous one cannot gain from them); they vote like the others
        cands += [attempt(q["question"], as_of, ctx, llm, candidate_seed(q["id"], n + j), THINK_TEMPERATURE, msgs, think=True)
                  for j in range(think)]
    clusters = cluster([c.answer for c in cands])
    feats = features(clusters, len(cands), [c.repairs for c in cands], hits[0].score if hits else 0.0, flags)
    p = calibrator.predict(feats) if calibrator else None
    final = decide(clusters, flags, p, calibrator.tau if calibrator else 0.0, feats["agree"], agree_min if len(cands) >= 3 else 0.0)
    for r in range(THINK_ROUNDS if think_more else 0):  # still split and abstaining: more reasoning votes, round by round
        if final["type"] != "abstain" or len(clusters) <= 1:
            break
        cands += [attempt(q["question"], as_of, ctx, llm, candidate_seed(q["id"], 100 * r + j), THINK_TEMPERATURE, msgs,
                          think=True) for j in range(think_more)]
        clusters = cluster([c.answer for c in cands])
        feats = features(clusters, len(cands), [c.repairs for c in cands], hits[0].score if hits else 0.0, flags)
        p = calibrator.predict(feats) if calibrator else None
        final = decide(clusters, flags, p, calibrator.tau if calibrator else 0.0, feats["agree"], agree_min)
    why = implausible(final, q["question"])  # an answer the question itself rules out (zero, 130% share, 2.5 orders...)
    if why:
        final = {"type": "abstain"}
    log = {"id": q["id"], "final": final, "implausible": why, "seconds": round(time.time() - t0, 2), "flags": flags, "p": p,
           "prompt_hash": hashlib.sha1(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()[:16],
           "features": feats, "clusters": [{"answer": c.answer, "members": c.members} for c in clusters],
           "candidates": [{"code": c.code, "answer": c.answer, "error": c.error, "repairs": c.repairs,
                           "seconds": round(c.seconds, 2)} for c in cands]}
    return final, log


def main(data_dir: Path, result_dir: Path, budget_seconds: float, llms: list, n_candidates: int,
         cache_dir: Path, fewshot_path: Path | None = None, workers_per_llm: int = 2, calibrator=None,
         resume: bool = False, exclude_own_shop: bool = False) -> None:
    t_start = time.monotonic()  # loading shops counts against the budget
    data_dir, result_dir = Path(data_dir), Path(result_dir)
    (result_dir / "logs").mkdir(parents=True, exist_ok=True)
    with open(data_dir / "questions.jsonl", encoding="utf-8") as f:
        qs = sorted((json.loads(line) for line in f if line.strip()), key=lambda q: (q["business_id"], q["id"]))
    previous = _finished(result_dir, qs) if resume else {}
    todo = [q for q in qs if q["id"] not in previous]
    rulebook = (data_dir / "rulebook.md").read_text(encoding="utf-8")
    bank = load_bank(fewshot_path)
    shops = sorted({q["business_id"] for q in qs})
    ctxs = {}
    for b, res in load_all([data_dir / "data" / b for b in shops], cache_dir).items():
        if isinstance(res, Exception):
            print(f"load failed for {b}: {res!r}", flush=True)  # its questions abstain
        else:
            ctxs[b] = Context(res, cache_path(data_dir / "data" / b, cache_dir), data_dir / "calendar.csv", rulebook)
    server = {b: llms[i % len(llms)] for i, b in enumerate(shops)}  # fixed shop -> server assignment

    def profile(b):
        try:
            s, probs = shop_sales(ctxs[b].business, server[b], profile_path(ctxs[b].pkl), date.today())
        except Exception as e:  # e.g. the server dropped the call: this shop just keeps the LLM path
            s, probs = None, [f"{type(e).__name__}: {e}"]
        ctxs[b] = dataclasses.replace(ctxs[b], sales=s)
        print(f"profile {b}: {'OK' if s is not None else 'LLM path only: ' + ' | '.join(probs)}", flush=True)

    with ThreadPoolExecutor(workers_per_llm * len(llms)) as ex:  # one LLM call (+ repairs) per shop
        list(ex.map(profile, [b for b in shops if b in ctxs]))
    budget = Budget(budget_seconds - (time.monotonic() - t_start), len(todo), n_candidates,
                    parallel=workers_per_llm * len(llms))

    def job(q):
        """The guide's log record (id, answer, elapsed_ms, thinking, code, output) on top of the pipeline's own log."""
        t0 = time.monotonic()
        trace_reset()
        final, log = _job(q)
        log.update(answer=final, elapsed_ms=int((time.monotonic() - t0) * 1000), thinking=TRACE.thinking or None,
                   code=TRACE.code or None, output=TRACE.output or None)
        route_q = {"direct": q["question"], "corrected": log.get("corrected"), "rewrite": log.get("rewritten")}
        if log.get("route") in route_q:  # answered by the packaged library: the function and its actual inputs
            call = "src/datamate/direct.py::route"
            log["inputs"] = {"question": route_q[log["route"]], "as_of": q["as_of_date"],
                             "data_dir": f"/data/data/{q['business_id']}"}
            log["code"] = [call] + (TRACE.code or []) if log["route"] == "rewrite" else call
            log["output"] = [final] + (TRACE.output or []) if log["route"] == "rewrite" else final
        return final, log

    def _job(q):
        n, t0 = budget.next_n(), time.monotonic()
        try:
            if n == 0:
                return {"type": "abstain"}, {"id": q["id"], "final": {"type": "abstain"}, "error": "time budget exhausted"}
            if q["business_id"] not in ctxs:
                raise RuntimeError("business failed to load")
            return solve(q, ctxs[q["business_id"]], server[q["business_id"]], n, bank, calibrator, exclude_own_shop,
                         full_n=n_candidates)
        except Exception:
            return {"type": "abstain"}, {"id": q["id"], "final": {"type": "abstain"}, "error": traceback.format_exc()[-2000:]}
        finally:
            budget.record(n, time.monotonic() - t0)

    done, lock = set(), threading.Lock()
    with open(result_dir / "submission.jsonl", "w", encoding="utf-8") as sub, \
            ThreadPoolExecutor(workers_per_llm * len(llms)) as ex:
        for qid, final in previous.items():
            sub.write(json.dumps({"id": qid, **final}, ensure_ascii=False) + "\n")
            done.add(qid)
        sub.flush()
        futs = {ex.submit(job, q): q for q in todo}
        for fut in as_completed(futs):
            q = futs[fut]
            final, log = fut.result()
            with lock:
                sub.write(json.dumps({"id": q["id"], **final}, ensure_ascii=False) + "\n")
                sub.flush()
                (result_dir / "logs" / f"{q['id']}.json").write_text(
                    json.dumps(log, ensure_ascii=False, default=str), encoding="utf-8")
                done.add(q["id"])
        for q in qs:  # never leave an id out
            if q["id"] not in done:
                sub.write(json.dumps({"id": q["id"], "type": "abstain"}) + "\n")


def _finished(result_dir: Path, qs: list[dict]) -> dict[str, dict]:
    """Final answers already logged by an interrupted run; a missing or half-written log is redone."""
    out = {}
    for q in qs:
        p = result_dir / "logs" / f"{q['id']}.json"
        try:
            out[q["id"]] = json.loads(p.read_text(encoding="utf-8"))["final"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


if __name__ == "__main__":
    env = os.environ.get
    urls = env("DATAMATE_LLM_URLS", "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1").split(",")
    model = env("DATAMATE_MODEL", "qwen")
    cal_path = Path(env("DATAMATE_CALIBRATOR", "calibrator.pkl"))
    main(Path(env("DATAMATE_DATA", "/data")), Path(env("DATAMATE_RESULT", "/result")),
         float(env("DATAMATE_BUDGET_S", str(6 * 3600 - 1800))), [LLM(u, model) for u in urls],
         int(env("DATAMATE_N", "8")), Path(env("DATAMATE_CACHE", "/tmp/datamate_cache")),
         Path(env("DATAMATE_FEWSHOT", "fewshot/bank.jsonl")),
         workers_per_llm=int(env("DATAMATE_WORKERS", "32")),  # = concurrent requests each server serves
         calibrator=Calibrator.load(cal_path) if cal_path.exists() else None,
         resume=env("DATAMATE_RESUME", "0") == "1",
         exclude_own_shop=env("DATAMATE_EXCLUDE_OWN_SHOP", "0") == "1")  # train runs only
