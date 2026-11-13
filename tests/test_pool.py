import json

from datamate.pool import pool


def write_run(d, answers: dict, route="code"):
    (d / "logs").mkdir(parents=True)
    (d / "submission.jsonl").write_text("".join(json.dumps({"id": q, "type": "number", "answer": v[0]}) + "\n"
                                                for q, v in answers.items()), encoding="utf-8")
    for q, votes in answers.items():
        (d / "logs" / f"{q}.json").write_text(json.dumps({"id": q, "route": route, "candidates": [
            {"answer": {"type": "number", "answer": v}} for v in votes]}), encoding="utf-8")


def test_pooled_votes_decide_and_library_answers_stay(tmp_path):
    qs = [{"id": "q1", "question": "doanh thu"}, {"id": "q2", "question": "doanh thu"}]
    write_run(tmp_path / "a", {"q1": [7, 7, 5, 5], "q2": [1, 1, 1, 1]})
    write_run(tmp_path / "b", {"q1": [5, 5, 5, 5], "q2": [2, 2, 2, 2]})
    out = tmp_path / "a" / "submission.jsonl"
    assert pool(qs, [tmp_path / "a", tmp_path / "b"], out, agree=0.67) == 2
    rows = {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert rows["q1"]["answer"] == 5 and rows["q2"]["type"] == "abstain"  # 6/8 agree; 4/8 split
    assert len((tmp_path / "a" / "logs" / "pooled_changes.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_a_pass_that_stopped_early_leaves_the_first_pass_answer(tmp_path):
    qs = [{"id": "q1", "question": "doanh thu"}]
    write_run(tmp_path / "a", {"q1": [3, 3, 3]})
    (tmp_path / "b" / "logs").mkdir(parents=True)
    out = tmp_path / "a" / "submission.jsonl"
    assert pool(qs, [tmp_path / "a", tmp_path / "b"], out) == 0
