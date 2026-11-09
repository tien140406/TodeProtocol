"""v17 files from the pod's vote logs, on top of a base submission (v16b).

a) cross-check: a rewrite answer (one vote) that the code path contradicts with >= --agree of its candidates is dropped;
b) the same plus the abstained questions answered from their merged votes (the v16 run's candidates + the extra
   thinking candidates), at >= --agree and plausible.
usage: uv run python scripts/build_v17.py result/public_v16b/submission.jsonl result/public_v16_rw_router/submission.jsonl \
       result/public_v17_votes_rw.jsonl result/public_v16_votes.jsonl result/public_v17_votes_think.jsonl result/public_v17
"""
import json
import sys
from pathlib import Path

from datamate.vote import cluster, implausible


def top(answers: list) -> tuple[dict | None, float]:
    """Winning answer and its share of all candidates (failed ones count against it)."""
    cl = sorted(cluster([a for a in answers if a is not None]), key=lambda c: -c.size)
    return (cl[0].answer, cl[0].size / len(answers)) if cl and answers else (None, 0.0)


def same(a: dict, b: dict) -> bool:
    return len(cluster([a, b])) == 1


def contradicted(rewrite: dict, answers: list, agree: float) -> bool:
    win, share = top(answers)
    return win is not None and share >= agree and not same(win, rewrite)


def voted(answers: list, question: str, agree: float) -> dict | None:
    win, share = top(answers)
    return win if win is not None and share >= agree and not implausible(win, question) else None


def main(base_f, router_f, rw_votes_f, old_votes_f, think_votes_f, out, agree=0.75):
    load = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]
    base = {r["id"]: r for r in load(base_f)}
    router = {r["id"]: r for r in load(router_f)}
    qtext = {q["id"]: q["question"] for q in load("data/public_test/questions.jsonl")}
    order = list(base)
    a, dropped = dict(base), 0
    for v in load(rw_votes_f):
        i = v["id"]
        rw = {k: x for k, x in base[i].items() if k != "id"}
        if base[i]["type"] != "abstain" and router[i]["type"] == "abstain" and contradicted(rw, v["answers"], agree):
            a[i], dropped = {"id": i, "type": "abstain"}, dropped + 1
    merged = {}
    for f in (old_votes_f, think_votes_f):
        for v in load(f):
            merged.setdefault(v["id"], []).extend(v["answers"])
    b, added = dict(a), 0
    for i, answers in merged.items():
        if base[i]["type"] == "abstain" and a[i]["type"] == "abstain":
            win = voted(answers, qtext[i], agree)
            if win is not None:
                b[i], added = {"id": i, **win}, added + 1
    for name, rows in (("a", a), ("b", b)):
        d = Path(f"{out}{name}")
        d.mkdir(parents=True, exist_ok=True)
        (d / "submission.jsonl").write_text("".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in order),
                                            encoding="utf-8")
    print(f"rewrite answers dropped {dropped}; abstained answered {added}; "
          f"answered a={sum(r['type'] != 'abstain' for r in a.values())} b={sum(r['type'] != 'abstain' for r in b.values())}")


if __name__ == "__main__":
    main(*sys.argv[1:7])
