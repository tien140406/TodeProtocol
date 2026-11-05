from datamate.rewrite import _same_question, answer_by_rewrite
from datamate.sales import Sales
from tests.test_sales import AS_OF, PROFILE, tables


class Fake:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, messages, seed, temperature, max_tokens=2048):
        return self.reply


def s():
    return Sales(tables(), PROFILE, AS_OF)


def test_rewrite_answered_by_library(monkeypatch):
    import datamate.rewrite as rw
    monkeypatch.setattr(rw, "STRUCTURED", False)  # free-sentence mode
    ans, r = answer_by_rewrite("tổng giá trị các đơn bán ra tháng 3/2025 là bao nhiêu", AS_OF, s(),
                               Fake("CÂU: doanh thu tháng 3/2025"), [])
    assert r == "doanh thu tháng 3/2025" and ans == {"type": "number", "answer": 195000}


def test_guards_reject_changed_meaning():
    q = "doanh thu của khách An tháng 3/2025 thế nào"
    assert not _same_question(q, "doanh thu tháng 3/2025", AS_OF, [])           # dropped the customer condition
    assert not _same_question("doanh thu tháng 3/2025 ra sao", "doanh thu tháng 2/2025", AS_OF, [])  # other period
    assert not _same_question("doanh thu tháng 3/2025 ra sao", "doanh thu các đơn trả bằng tiền mặt tháng 3/2025",
                              AS_OF, [])                                       # invented a payment filter
    assert not _same_question("top 3 hàng chạy tháng 3/2025", "top 5 mặt hàng bán chạy nhất tháng 3/2025", AS_OF, [])


def test_llm_saying_no_means_no_answer():
    assert answer_by_rewrite("khách còn nợ bao nhiêu", AS_OF, s(), Fake("KHÔNG"), [])[0] is None


def test_structured_parse_renders_the_chosen_template():
    from datamate.rewrite import _LINES, answer_by_rewrite
    import json as _json
    no = _LINES.index("doanh thu <kỳ>") + 1
    ans, r = answer_by_rewrite("cửa hàng thu đc bao nhiêu tiền tháng 3/2025", AS_OF, s(),
                               Fake(_json.dumps({"mau": no, "o": {"<kỳ>": "tháng 3/2025"}})), [])
    assert r == "doanh thu tháng 3/2025" and ans == {"type": "number", "answer": 195000}


def test_render_refuses_missing_slots_and_unoffered_choices():
    from datamate.rewrite import _LINES, render
    pay = next(i for i, t in enumerate(_LINES, 1) if t.startswith("doanh thu các đơn trả bằng <tiền mặt"))
    slot = _LINES[pay - 1].split(" <kỳ>")[0].split("bằng ")[1]
    assert render(pay, {slot: "bitcoin", "<kỳ>": "tháng 3/2025"}) is None
    assert render(pay, {slot: "cod"}) is None
    assert render(999, {}) is None


def test_guards_keep_quantity_and_share_questions_apart():
    assert not _same_question("tháng 3/2025 bán được bao nhiêu chai Bia lon", "doanh thu Bia lon tháng 3/2025", AS_OF, [])
    assert not _same_question("phần của khách thân thiết trong doanh thu tháng 3/2025 là mấy phần trăm",
                              "doanh thu từ khách nhóm thân thiết tháng 3/2025", AS_OF, [])


def test_guard_accepts_the_same_question_said_another_way():
    from datetime import date
    from datamate.rewrite import _same_question
    d = date(2026, 6, 12)
    assert _same_question("Tháng 6/2025 ai mua hàng nhiều tiền nhất?", "khách nào chi nhiều tiền nhất tháng 6/2025", d, [])
    assert _same_question("So cùng kỳ năm trước, doanh thu tháng 1/2026 tăng/giảm mấy phần trăm?",
                          "doanh thu tháng 1/2026 tăng hay giảm bao nhiêu % so với cùng kỳ năm trước", d, [])
    assert not _same_question("tháng 8/2025 bán ra bn bộ van dây gas", "doanh thu bộ van dây gas tháng 8/2025", d, [])


def test_votes_must_agree():
    from datamate.rewrite import agreed
    a = {"type": "number", "answer": 5}
    assert agreed([(a, "r1"), (dict(a), "r2")]) == a
    assert agreed([(a, "r1"), ({"type": "number", "answer": 6}, "r2")]) is None  # disagreement: abstain
    assert agreed([(a, "r1"), (None, None)]) is None and agreed([(None, None)]) is None
