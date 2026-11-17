import json
from pathlib import Path

from datamate.run import main

GOOD = "```python\ndef answer(tables, periods, as_of):\n    return {'type': 'number', 'value': tables['so']['Tiền'].sum()}\n```"


class FakeLLM:
    def complete(self, messages, seed, temperature, max_tokens=2048):
        if "BOOM" in messages[-1]["content"]:
            raise RuntimeError("server died")
        return GOOD


def make_split(tmp_path: Path) -> Path:
    s = tmp_path / "split"
    d = s / "data" / "biz_a"
    d.mkdir(parents=True)
    (d / "README.md").write_text("# Dữ liệu biz_a\n- Dữ liệu có đến hết 31/03/2025.\n", encoding="utf-8")
    (d / "so.csv").write_text("Ngày,Tiền\n01/03/2025,1000\n02/03/2025,2500\n", encoding="utf-8")
    (s / "rulebook.md").write_text("# Rulebook\n", encoding="utf-8")
    (s / "calendar.csv").write_text("date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday\n", encoding="utf-8")
    qs = [{"id": "q1", "business_id": "biz_a", "question": "tổng tiền", "as_of_date": "2025-03-31"},
          {"id": "q2", "business_id": "biz_a", "question": "BOOM", "as_of_date": "2025-03-31"},
          {"id": "q3", "business_id": "biz_a", "question": "tổng tiền tháng này", "as_of_date": "2025-03-31"}]
    (s / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    return s


def test_run_writes_every_id_and_survives_errors(tmp_path):
    split, out = make_split(tmp_path), tmp_path / "result"
    main(split, out, budget_seconds=3600, llms=[FakeLLM()], n_candidates=2, cache_dir=tmp_path / "cache")
    rows = {r["id"]: r for r in map(json.loads, (out / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    assert set(rows) == {"q1", "q2", "q3"}
    assert rows["q1"] == {"id": "q1", "type": "number", "answer": 3500}
    assert rows["q2"]["type"] == "abstain"
    log = json.loads((out / "logs" / "q1.json").read_text(encoding="utf-8"))
    assert log["id"] == "q1" and log["final"]["answer"] == 3500 and "seconds" in log and len(log["candidates"]) == 2
    # the organizers' guide: id, answer, elapsed_ms, thinking (null without reasoning), code and output when code ran
    assert log["answer"] == {"type": "number", "answer": 3500}
    assert isinstance(log["elapsed_ms"], int) and log["thinking"] is None
    assert "def answer" in log["code"][0] and log["output"][0]["value"] == 3500


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_budget_shrinks_n_then_abstains():
    from datamate.run import Budget
    clock = FakeClock()
    b = Budget(total_s=100, n_questions=10, n_max=8, clock=clock, reserve_s=10)
    ns = []
    for _ in range(10):
        n = b.next_n()
        ns.append(n)
        if n:
            clock.t += 30
            b.record(n, 30)
        else:
            b.record(0, 0)
    assert ns[0] == 8 and 1 in ns and ns[-1] == 0
    assert all(a >= c for a, c in zip(ns, ns[1:]))  # never grows back here


def test_run_with_no_budget_still_writes_every_id(tmp_path):
    split, out = make_split(tmp_path), tmp_path / "result"
    main(split, out, budget_seconds=0, llms=[FakeLLM()], n_candidates=2, cache_dir=tmp_path / "cache")
    rows = [json.loads(l) for l in (out / "submission.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(r["id"] for r in rows) == ["q1", "q2", "q3"] and all(r["type"] == "abstain" for r in rows)


class LowConfidence:
    tau = 0.5

    def predict(self, feats):
        return 0.1


def test_calibrator_low_p_abstains(tmp_path):
    split, out = make_split(tmp_path), tmp_path / "result"
    main(split, out, budget_seconds=3600, llms=[FakeLLM()], n_candidates=1, cache_dir=tmp_path / "cache",
         calibrator=LowConfidence())
    rows = {r["id"]: r for r in map(json.loads, (out / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    assert rows["q1"]["type"] == "abstain"
    assert json.loads((out / "logs" / "q1.json").read_text(encoding="utf-8"))["p"] == 0.1


class ExplodingLLM:
    def complete(self, messages, seed, temperature, max_tokens=2048):
        raise AssertionError("resume must not call the model for finished questions")


def test_resume_skips_logged_questions(tmp_path):
    split, out = make_split(tmp_path), tmp_path / "result"
    main(split, out, budget_seconds=3600, llms=[FakeLLM()], n_candidates=1, cache_dir=tmp_path / "cache")
    first = sorted((out / "submission.jsonl").read_text(encoding="utf-8").splitlines())
    (out / "logs" / "q3.json").write_text("{broken", encoding="utf-8")  # half-written log from a killed run
    main(split, out, budget_seconds=3600, llms=[ExplodingLLM()], n_candidates=1, cache_dir=tmp_path / "cache", resume=True)
    rows = {r["id"]: r for r in map(json.loads, (out / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    assert set(rows) == {"q1", "q2", "q3"}
    assert rows["q1"] == {"id": "q1", "type": "number", "answer": 3500}  # kept from the first run
    assert rows["q3"]["type"] == "abstain"  # broken log -> recomputed; the exploding model makes it abstain


class SeedLLM:
    """Answers with its seed when disagree=True (every candidate differs), else a constant."""
    def __init__(self, disagree):
        self.disagree, self.calls, self.prompts = disagree, 0, []

    def complete(self, messages, seed, temperature, max_tokens=2048):
        if "HỒ SƠ BÁN HÀNG" in messages[0]["content"]:  # per-shop profile, not a question candidate
            return "không có"
        if messages[0]["content"].startswith(("Bạn chuyển câu hỏi", "Bạn đọc câu hỏi")):  # rewrite step, not a candidate
            return '{"mau": 0}'
        self.calls += 1
        self.prompts.append(messages[-1]["content"])
        if "BOOM" in messages[-1]["content"]:
            raise RuntimeError("server died")
        v = seed % 997 + 1 if self.disagree else 7
        return f"```python\ndef answer(tables, periods, as_of):\n    return {{'type': 'number', 'value': {v}}}\n```"


def test_adaptive_voting_stops_when_first_three_agree(tmp_path):
    llm = SeedLLM(disagree=False)
    main(make_split(tmp_path), tmp_path / "r", 3600, [llm], n_candidates=8, cache_dir=tmp_path / "c")
    assert llm.calls == 3 + 1 + 3  # q1 and q3 stop after 3 agreeing candidates; q2 fails on its first call


def test_adaptive_voting_extends_on_disagreement(tmp_path):
    llm = SeedLLM(disagree=True)
    main(make_split(tmp_path), tmp_path / "r", 3600, [llm], n_candidates=8, cache_dir=tmp_path / "c")
    assert llm.calls == 8 + 1 + 8


def test_fewshots_from_own_shop_are_excluded_on_train(tmp_path):
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps({"business_id": "biz_a", "question_norm": "tổng tiền", "code": "OWN-SHOP-CODE", "type": "number"}) + "\n",
                    encoding="utf-8")
    split, llm = make_split(tmp_path), SeedLLM(disagree=False)
    main(split, tmp_path / "r", 3600, [llm], 1, tmp_path / "c", fewshot_path=bank, exclude_own_shop=True)
    assert llm.prompts and all("OWN-SHOP-CODE" not in p for p in llm.prompts)
    llm2 = SeedLLM(disagree=False)
    main(split, tmp_path / "r2", 3600, [llm2], 1, tmp_path / "c", fewshot_path=bank)
    assert any("OWN-SHOP-CODE" in p for p in llm2.prompts)


class ProfileLLM(SeedLLM):
    """Returns a valid profile for the profile prompt; question candidates answer 7."""
    PROFILE = {"lines": {"table": "so", "order_id": None, "product": None, "qty": None, "amount": "Tiền"},
               "date": {"table": "so", "column": "Ngày"}}

    def complete(self, messages, seed, temperature, max_tokens=2048):
        if "HỒ SƠ BÁN HÀNG" in messages[0]["content"]:
            return "```json\n" + json.dumps(self.PROFILE, ensure_ascii=False) + "\n```"
        return super().complete(messages, seed, temperature, max_tokens)


def test_plain_revenue_question_takes_the_deterministic_path(tmp_path):
    split = make_split(tmp_path)
    qs = [{"id": "q1", "business_id": "biz_a", "question": "doanh thu tháng 3/2025 là bao nhiêu", "as_of_date": "2025-03-31"},
          {"id": "q2", "business_id": "biz_a", "question": "tổng tiền", "as_of_date": "2025-03-31"}]
    (split / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    llm = ProfileLLM(disagree=False)
    main(split, tmp_path / "r", 3600, [llm], n_candidates=1, cache_dir=tmp_path / "c")
    rows = {r["id"]: r for r in map(json.loads, (tmp_path / "r" / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    assert rows["q1"] == {"id": "q1", "type": "number", "answer": 3500}  # library, not the model's 7
    assert rows["q2"]["answer"] == 7 and llm.calls == 1  # unrecognized wording still goes to the model
    assert json.loads((tmp_path / "r" / "logs" / "q1.json").read_text(encoding="utf-8"))["route"] == "direct"


def test_code_path_adds_reasoning_votes_only_while_split(monkeypatch):
    from datetime import date

    import datamate.run as run
    from datamate.agent import Candidate

    plain = iter([1, 2, 1, 2, 1, 2, 1, 2])  # 8 plain candidates split 4/4
    calls = []

    def fake_attempt(question, as_of, ctx, llm, seed, temperature, msgs, think=False):
        calls.append(think)
        v = 1 if think else next(plain)
        return Candidate("code", {"type": "number", "answer": v}, 0, None, 0.0, None)

    monkeypatch.setattr(run, "attempt", fake_attempt)
    q = {"id": "q1", "question": "doanh thu tháng 3"}
    final, log = run.code_path(q, date(2025, 3, 31), None, None, 8, [], [], [], agree_min=0.75, gate=False,
                               think=0, think_more=8)
    assert calls.count(True) == 8 and final == {"type": "number", "answer": 1}  # 12/16 agree after reasoning votes
    calls.clear()
    plain = iter([5] * 3)
    final, _ = run.code_path(q, date(2025, 3, 31), None, None, 8, [], [], [], agree_min=0.75, gate=False,
                             think=0, think_more=8)
    assert True not in calls and final["answer"] == 5  # unanimous: no reasoning votes


def test_reasoning_rounds_stop_once_the_vote_settles(monkeypatch):
    from datetime import date

    import datamate.run as run
    from datamate.agent import Candidate

    monkeypatch.setattr(run, "THINK_ROUNDS", 4)
    plain = iter([1, 2] * 4)
    think_votes = iter([3, 4, 3, 4] + [1] * 8)  # rounds 1-2 stay split, round 3 settles on 1 (12/20), round 4 never runs
    calls = []

    def fake_attempt(question, as_of, ctx, llm, seed, temperature, msgs, think=False):
        calls.append(think)
        return Candidate("code", {"type": "number", "answer": next(think_votes) if think else next(plain)}, 0, None, 0.0, None)

    monkeypatch.setattr(run, "attempt", fake_attempt)
    final, _ = run.code_path({"id": "q1", "question": "doanh thu"}, date(2025, 3, 31), None, None, 8, [], [], [],
                             agree_min=0.6, gate=False, think=0, think_more=4)
    assert calls.count(True) == 12 and final["answer"] == 1


def test_examples_are_dropped_when_the_prompt_would_not_fit(tmp_path, monkeypatch):
    import datamate.run as run
    bank = tmp_path / "bank.jsonl"
    bank.write_text("".join(json.dumps({"business_id": "x", "question_norm": f"tổng tiền {i}", "code": "EXAMPLE-CODE " * 50,
                                        "type": "number"}) + "\n" for i in range(3)), encoding="utf-8")
    split = make_split(tmp_path)
    llm = SeedLLM(disagree=False)
    main(split, tmp_path / "r", 3600, [llm], 1, tmp_path / "c", fewshot_path=bank)
    full = max(len(p) for p in llm.prompts)
    assert any(p.count("EXAMPLE-CODE") >= 150 for p in llm.prompts)
    monkeypatch.setattr(run, "PROMPT_CHARS", 0)
    llm2 = SeedLLM(disagree=False)
    main(split, tmp_path / "r2", 3600, [llm2], 1, tmp_path / "c", fewshot_path=bank)
    assert all("EXAMPLE-CODE" not in p for p in llm2.prompts) and max(len(p) for p in llm2.prompts) < full


def test_question_on_a_foreign_rule_skips_the_library(tmp_path, monkeypatch):
    import datamate.run as run
    split = make_split(tmp_path)
    qs = [{"id": "q1", "business_id": "biz_a", "question": "doanh thu tháng 3/2025 là bao nhiêu", "as_of_date": "2025-03-31"}]
    (split / "questions.jsonl").write_text(json.dumps(qs[0], ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(run, "library_may_answer", lambda q, rulebook: False)
    main(split, tmp_path / "r", 3600, [ProfileLLM(disagree=False)], n_candidates=1, cache_dir=tmp_path / "c")
    row = json.loads((tmp_path / "r" / "submission.jsonl").read_text(encoding="utf-8"))
    assert row["answer"] == 7  # the model's answer, not the library's 3500
