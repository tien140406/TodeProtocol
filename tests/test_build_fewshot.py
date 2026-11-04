import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("build_fewshot", Path(__file__).parent.parent / "scripts" / "build_fewshot.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)


def test_keeps_first_correct_candidate(tmp_path):
    split, logs = tmp_path / "split", tmp_path / "res" / "logs"
    split.mkdir(), logs.mkdir(parents=True)
    (split / "questions.jsonl").write_text(
        '{"id":"q1","business_id":"a","question":"dthu tháng này","as_of_date":"2025-03-31"}\n'
        '{"id":"q2","business_id":"a","question":"x","as_of_date":"2025-03-31"}\n', encoding="utf-8")
    (split / "answers.jsonl").write_text('{"id":"q1","type":"number","answer":5,"alias":[]}\n'
                                         '{"id":"q2","type":"number","answer":1,"alias":[]}\n', encoding="utf-8")
    (logs / "q1.json").write_text(json.dumps({"id": "q1", "candidates": [
        {"code": "WRONG", "answer": {"type": "number", "answer": 4}},
        {"code": "RIGHT", "answer": {"type": "number", "answer": 5}}]}), encoding="utf-8")
    (logs / "q2.json").write_text(json.dumps({"id": "q2", "candidates": [{"code": "W", "answer": None}]}), encoding="utf-8")
    out = tmp_path / "bank.jsonl"
    assert bf.build(split, out, [tmp_path / "res"]) == 1
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"business_id": "a", "question_norm": "doanh thu tháng này", "code": "RIGHT", "type": "number"}]
