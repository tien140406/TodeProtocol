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


def test_rewrite_answered_by_library():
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
