"""Few-shot bank from a run.py result on TRAIN: first candidate per question whose answer matches gold.

usage: DATAMATE_DATA=data/train DATAMATE_RESULT=result/train_n8 DATAMATE_N=8 uv run python -m datamate.run
       uv run python scripts/build_fewshot.py data/train result/train_n8 fewshot/bank.jsonl
Never point this at public/private test (rules forbid training on them).
"""
import json
import sys
from pathlib import Path

from datamate.linking import normalize_question
from datamate.scorer import score_one


def build(split: Path, result_dir: Path, out: Path) -> int:
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(split / "answers.jsonl", encoding="utf-8")}
    qs = [json.loads(l) for l in open(split / "questions.jsonl", encoding="utf-8")]
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for q in qs:
            p = result_dir / "logs" / f"{q['id']}.json"
            if not p.exists() or q["id"] not in gold:
                continue
            cands = json.loads(p.read_text(encoding="utf-8")).get("candidates", [])
            ok = next((c for c in cands if c.get("code") and score_one(c.get("answer"), gold[q["id"]]) == 1), None)
            if ok:
                f.write(json.dumps({"business_id": q["business_id"], "question_norm": normalize_question(q["question"]),
                                    "code": ok["code"], "type": gold[q["id"]]["type"]}, ensure_ascii=False) + "\n")
                n += 1
    return n


if __name__ == "__main__":
    print(build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])), "entries")
