"""Pooled vote of several passes over one split: questions every pass sent to the code path vote on the candidates of
all passes; the rest keep the first pass's answer (library, rewrite and rule answers do not depend on sampling).

usage: python -m datamate.pool QUESTIONS.jsonl OUT.jsonl RESULT_DIR [RESULT_DIR ...] [--agree 0.67]
A pass that stopped early (time limit) simply has fewer logs: its missing questions keep the other passes' votes.
"""
import argparse
import json
import os
from pathlib import Path

from datamate.vote import cluster, implausible

AGREE = float(os.environ.get("DATAMATE_POOL_AGREE", "0.67"))  # public: pooled D+E+F at 0.67 0.730 vs F alone 0.726


def _log(run: Path, qid: str) -> dict | None:
    try:
        return json.loads((run / "logs" / f"{qid}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pooled(question: dict, first: dict, runs: list[Path], agree: float = AGREE) -> dict:
    """The pooled answer of one question; `first` is the first pass's submission row."""
    logs = [lg for lg in (_log(r, question["id"]) for r in runs) if lg is not None]
    if len(logs) < 2 or any((lg.get("route") or "code") != "code" for lg in logs):
        return first
    answers = [c.get("answer") for lg in logs for c in lg.get("candidates") or []]
    n = sum(1 for a in answers if a is not None)
    top = cluster(answers)
    if not top or not n or top[0].size / n < agree or top[0].answer.get("type") in (None, "unanswerable") \
            or implausible(top[0].answer, question["question"]):
        return {"id": question["id"], "type": "abstain"}
    return {"id": question["id"], **top[0].answer}


def pool(questions: list[dict], runs: list[Path], out: Path, agree: float = AGREE) -> int:
    """Write the pooled submission (atomically); returns how many answers differ from the first pass."""
    first = {}
    for line in open(runs[0] / "submission.jsonl", encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:  # a half-written last line of a killed pass
            continue
        first[r["id"]] = r
    rows, changes = [], []
    for q in questions:
        base = first.get(q["id"], {"id": q["id"], "type": "abstain"})
        row = pooled(q, base, runs, agree)
        if row != base:
            changes.append({"id": q["id"], "pass1": base, "pooled": row})
        rows.append(row)
    if (out.parent / "logs").is_dir():  # the per-question logs show pass 1; the answers pooling changed are listed here
        (out.parent / "logs" / "pooled_changes.jsonl").write_text(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in changes), encoding="utf-8")
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out)
    return len(changes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path), ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--agree", type=float, default=AGREE)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    print(f"pooled {len(a.runs)} passes: {pool(qs, a.runs, a.out, a.agree)} answers changed", flush=True)


if __name__ == "__main__":
    main()
