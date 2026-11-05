"""Fit the abstain calibrator from a run.py result on TRAIN (logs with features + top cluster), LOBO.

usage: uv run python scripts/fit_calibrator.py data/train result/train_n8 calibrator.pkl
"""
import json
import sys
from pathlib import Path

from datamate.calibrate import choose_tau, fit_lobo
from datamate.scorer import score_one


def fit(split: Path, result_dir: Path, out: Path) -> dict:
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(split / "answers.jsonl", encoding="utf-8")}
    biz = {json.loads(l)["id"]: json.loads(l)["business_id"] for l in open(split / "questions.jsonl", encoding="utf-8")}
    feats, scores, groups = [], [], []
    for p in sorted((result_dir / "logs").glob("*.json")):
        log = json.loads(p.read_text(encoding="utf-8"))
        if not log.get("clusters") or log["id"] not in gold:
            continue  # nothing to answer: decide() already abstains / flags unanswerable
        top = log["clusters"][0]["answer"]
        if top["type"] == "unanswerable":
            continue  # unanswerable goes through the rule-flag gate, not tau
        feats.append(log["features"])
        scores.append(score_one(top, gold[log["id"]]))
        groups.append(biz[log["id"]])
    cal, oof = fit_lobo(feats, scores, groups)
    cal.tau = choose_tau(oof, scores)
    cal.save(out)
    n = len(scores)
    return {"n": n, "tau": cal.tau, "pa_answer_all": sum(scores) / n,
            "pa_lobo_with_tau": sum(s for s, p in zip(scores, oof) if p > cal.tau) / n}


if __name__ == "__main__":
    print(json.dumps(fit(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])), indent=1))
