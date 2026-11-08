from datamate.gate import kind, llm_may_answer


def test_low_precision_kinds_are_skipped():
    assert kind("Tháng 6/2025 cửa hàng thu được bao nhiêu tiền khách trả nợ?") == "debt"
    assert not llm_may_answer("tháng 2/2025 có total bao nhiu đợt giao hàng")
    assert not llm_may_answer("tháng 3/2025 bán ra bao nhiêu kg nếp cái hoa vàng")


def test_other_questions_go_to_the_llm():
    assert llm_may_answer("Cho hỏi tổng tiền nhập hàng tháng này là bao nhiêu?")
    assert llm_may_answer("Tháng 5/2025 hàng nào có doanh thu cao nhất")


def test_skipped_kind_opens_when_the_shop_has_the_helper():
    class S:
        debt = object()
    assert llm_may_answer("tính đến hết hôm nay khách còn nợ bao nhiêu", S())
    assert not llm_may_answer("tính đến hết hôm nay khách còn nợ bao nhiêu", None)
    assert not llm_may_answer("tháng 2/2025 có bao nhiêu đợt giao hàng", S())  # no delivery helper: still skipped
