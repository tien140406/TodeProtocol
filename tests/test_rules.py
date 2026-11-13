from datamate.rules import foreign, library_may_answer, relevant, rows

REF = """# Rulebook
## 1. Đơn hàng
| Luật | Mặc định |
|---|---|
| Đơn bị huỷ | đơn có trạng thái huỷ. Đơn trả hàng **không** phải đơn huỷ |
| Đến hết ngày X, tính đến hôm nay | hỏi số còn lại (còn nợ, còn tồn…): tình trạng lúc hết ngày đó |
| Bán chạy | theo **số lượng** |
## 9. Đáp án
| Luật | Mặc định |
|---|---|
| Làm tròn | 2 chữ số |
"""
NEW = REF.replace("(còn nợ, còn tồn…)", "(còn nợ, còn tồn, chưa giao…)").replace(
    "| Bán chạy | theo **số lượng** |", "| Bán chạy | theo **doanh thu** |\n| Khách sộp nhất | giá trị trung bình một đơn cao nhất |\n"
    "### Sửa xe\n| Luật | Mặc định |\n|---|---|\n| Thợ làm nhiều nhất | theo **số lượt xe** |")


def test_rows_come_from_the_rule_sections_only():
    assert [t for t, _ in rows(REF)] == ["Đơn bị huỷ", "Đến hết ngày X, tính đến hôm nay", "Bán chạy"]


def test_relevant_rows_need_the_whole_short_term_and_respect_accents():
    assert [t for t, _ in relevant("khách nào sộp nhất tháng 5/2026", NEW)] == ["Khách sộp nhất"]
    assert [t for t, _ in relevant("tho nao lam nhieu nhat thang nay", NEW)] == ["Thợ làm nhiều nhất"]  # typed without accents
    assert relevant("mấy đơn bị hủy tháng này", NEW)[0][0] == "Đơn bị huỷ"
    assert relevant("doanh thu tháng 3 là bao nhiêu", NEW) == []
    assert relevant("khách nào mua nhiều nhất", NEW) == []  # 'sộp' is missing


def test_foreign_rows_are_new_or_reworded_not_merely_extended():
    assert foreign(REF, REF) == frozenset()
    assert foreign(NEW, REF) == {"Bán chạy", "Khách sộp nhất", "Thợ làm nhiều nhất"}  # the extended row is not foreign


def test_library_stays_away_from_questions_on_foreign_rules():
    assert not library_may_answer("khách sộp nhất tháng 5 là ai", NEW, REF)
    assert library_may_answer("mấy đơn bị huỷ tháng này", NEW, REF)
    assert library_may_answer("khách sộp nhất tháng 5 là ai", REF, REF)


def test_prompt_repeats_the_touched_rules_next_to_the_question():
    from datetime import date

    from datamate.loader import Business
    from datamate.prompt import build_messages
    b = Business("b", "readme", {}, None, None)
    user = build_messages("khách sộp nhất tháng 5/2026 là ai", date(2026, 6, 1), b, NEW, [], [], [])[1]["content"]
    assert "- **Khách sộp nhất**: giá trị trung bình một đơn cao nhất" in user
    assert user.index("Luật rulebook liên quan") < user.index("# Câu hỏi")
    assert "Luật rulebook liên quan" not in build_messages("doanh thu tháng 3", date(2026, 6, 1), b, NEW, [], [], [])[1]["content"]
