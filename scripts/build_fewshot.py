"""Few-shot bank from TRAIN runs: for each question, the first candidate whose answer matches gold.

usage: uv run python scripts/build_fewshot.py data/train fewshot/bank.jsonl result/eval_v15 result/eval_v14 ...
Each run dir holds logs/<id>.json (datamate.run) or log.jsonl (scripts/eval_train.py); earlier dirs win.
Never point this at public/private test (rules forbid training on them).
"""
import json
import sys
from pathlib import Path

from datamate.linking import normalize_question
from datamate.scorer import score_one


def _logs(run: Path):
    if (run / "log.jsonl").exists():
        yield from (json.loads(l) for l in open(run / "log.jsonl", encoding="utf-8") if l.strip())
    for p in sorted((run / "logs").glob("*.json")) if (run / "logs").exists() else []:
        yield json.loads(p.read_text(encoding="utf-8"))


def build(split: Path, out: Path, runs: list[Path]) -> int:
    gold = {j["id"]: j for j in map(json.loads, open(split / "answers.jsonl", encoding="utf-8"))}
    qs = {j["id"]: j for j in map(json.loads, open(split / "questions.jsonl", encoding="utf-8"))}
    bank = {}
    for run in runs:
        for log in _logs(run):
            qid = log.get("id")
            if qid in bank or qid not in gold or log.get("route") == "direct":
                continue
            ok = next((c for c in log.get("candidates", []) if c.get("code")
                       and score_one(c.get("answer"), gold[qid]) == 1), None)
            if ok:
                q = qs[qid]
                bank[qid] = {"business_id": q["business_id"], "question_norm": normalize_question(q["question"]),
                             "code": ok["code"], "type": gold[qid]["type"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in bank.values())
    return len(bank)


if __name__ == "__main__":
    print(build(Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]), "entries")
