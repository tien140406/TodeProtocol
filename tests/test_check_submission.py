import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_submission", Path(__file__).parent.parent / "scripts" / "check_submission.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def test_check_submission(tmp_path):
    (tmp_path / "questions.jsonl").write_text("".join(json.dumps({"id": f"q{i}"}) + "\n" for i in range(4)), encoding="utf-8")
    sub = tmp_path / "s.jsonl"
    sub.write_text('{"id":"q0","type":"number","answer":5}\n{"id":"q1","type":"abstain"}\n'
                   '{"id":"q2","type":"percent","answer":"12.4"}\n{"id":"q2","type":"unanswerable","reason":"x"}\n', encoding="utf-8")
    errs = cs.check(tmp_path, sub)
    assert any("percent answer must be a JSON number" in e for e in errs)
    assert any("missing" in e for e in errs) and any("more than once" in e for e in errs)
    sub.write_text("".join(json.dumps({"id": f"q{i}", "type": "abstain"}) + "\n" for i in range(4)), encoding="utf-8")
    assert cs.check(tmp_path, sub) == []
