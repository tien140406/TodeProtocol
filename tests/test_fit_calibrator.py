import importlib.util
import json
import random
from pathlib import Path

spec = importlib.util.spec_from_file_location("fit_calibrator", Path(__file__).parent.parent / "scripts" / "fit_calibrator.py")
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)


def test_fit_from_logs(tmp_path):
    split, logs = tmp_path / "split", tmp_path / "res" / "logs"
    split.mkdir(), logs.mkdir(parents=True)
    rng = random.Random(0)
    qs, ans = [], []
    for i in range(200):
        agree = rng.random()
        right = rng.random() < agree
        qs.append({"id": f"q{i}", "business_id": f"b{i % 5}", "question": "x", "as_of_date": "2025-01-01"})
        ans.append({"id": f"q{i}", "type": "number", "answer": 1, "alias": []})
        logs.joinpath(f"q{i}.json").write_text(json.dumps({"id": f"q{i}", "features": {"agree": agree},
            "clusters": [{"answer": {"type": "number", "answer": 1 if right else 2}, "members": [0]}]}), encoding="utf-8")
    (split / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs), encoding="utf-8")
    (split / "answers.jsonl").write_text("".join(json.dumps(a) + "\n" for a in ans), encoding="utf-8")
    r = fc.fit(split, tmp_path / "res", tmp_path / "cal.pkl")
    assert r["n"] == 200 and r["pa_lobo_with_tau"] >= r["pa_answer_all"] and (tmp_path / "cal.pkl").exists()
