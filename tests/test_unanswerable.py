from datetime import date

import pandas as pd

from datamate.unanswerable import mentioned_periods, unanswerable_flags
from tests.test_linking import shop

AS_OF = date(2026, 7, 9)
SALES = {"don_hang": pd.DataFrame({"Ngày": pd.to_datetime(["2025-03-01"]), "Khách": ["An"], "Tổng": [1]})}


def test_mentioned_periods():
    assert mentioned_periods("dthu thang 2/2025 bnhiu", AS_OF) == [(date(2025, 2, 1), date(2025, 2, 28))]
    assert mentioned_periods("Tháng 10 năm 2025 doanh thu", AS_OF) == [(date(2025, 10, 1), date(2025, 10, 31))]
    assert mentioned_periods("tháng 10 bán được bao nhiêu", date(2026, 5, 16)) == [(date(2025, 10, 1), date(2025, 10, 31))]
    assert mentioned_periods("ngày 14/06/2026 giá bao nhiêu", AS_OF) == [(date(2026, 6, 14), date(2026, 6, 14))]
    assert mentioned_periods("quý 2/2025", AS_OF) == [(date(2025, 4, 1), date(2025, 6, 30))]


def test_period_outside_data():
    b = shop(SALES)
    assert "period_outside_data" in unanswerable_flags("dthu thang 2/2025 bnhiu", AS_OF, b)
    assert "period_outside_data" not in unanswerable_flags("dthu thang 3/2025 bnhiu", AS_OF, b)
    assert "period_outside_data" not in unanswerable_flags("doanh thu hôm qua", AS_OF, b)


def test_previous_month_needed_for_change():
    b = shop(SALES)
    q = "Tháng 3/2025 doanh thu thay đổi bao nhiêu % so với tháng liền trước?"
    assert "period_outside_data" in unanswerable_flags(q, AS_OF, b)


def test_subjective():
    b = shop(SALES)
    assert "subjective" in unanswerable_flags("Nhân viên Phùng Thu Trang làm việc có tận tâm với khách không?", AS_OF, b)
    assert "subjective" in unanswerable_flags("Ai là người lành nghề nhất trong số nhân viên?", AS_OF, b)
    assert "subjective" not in unanswerable_flags("Nhân viên nào bán giỏi nhất tháng này", AS_OF, b)


def test_missing_capability_address():
    b = shop(SALES)
    assert "missing:address" in unanswerable_flags("Có bao nhiêu khách hàng ở đường Trần Não?", AS_OF, b)
    b2 = shop({**SALES, "khach": pd.DataFrame({"Tên": ["An"], "Địa chỉ": ["12 Trần Não"]})})
    assert "missing:address" not in unanswerable_flags("Có bao nhiêu khách hàng ở đường Trần Não?", AS_OF, b2)


def test_missing_capability_gender_and_stock():
    b = shop(SALES)
    assert "missing:gender" in unanswerable_flags("trong thang 5/2026, khach nu chiem bnhiu % doanh thu", AS_OF, b)
    assert "missing:stock" in unanswerable_flags("tồn kho red bull 250ml cuối ngày hôm nay là bao nhiêu lon", AS_OF, b)
    b2 = shop({**SALES, "TonKho": pd.DataFrame({"Hàng hóa": ["a"], "Tồn cuối": [1]})})
    assert "missing:stock" not in unanswerable_flags("tồn kho red bull 250ml cuối ngày hôm nay là bao nhiêu lon", AS_OF, b2)


def test_address_flag_ignores_food_names():
    b = shop(SALES)
    for q in ["dthu của Sữa tươi trân châu đường đen (L) tháng 6 năm 2025",
              "tháng 5 năm 2026 cửa hàng bán được mấy đĩa cơm chiên dương châu"]:
        assert "missing:address" not in unanswerable_flags(q, AS_OF, b)
    assert "missing:address" in unanswerable_flags("có bnhiu khách hàng ở đường hậu giang", AS_OF, b)
    assert "missing:address" in unanswerable_flags("Tháng 2/2025, khách đường Lê Trọng Tấn mua bao nhiêu", AS_OF, b)


SUN = date(2026, 11, 1)  # a Sunday


def _p(q, as_of=SUN):
    from datamate.unanswerable import question_periods
    return question_periods(q, as_of)


def test_relative_days():
    assert _p("dthu hôm nay là bao nhiêu") == [("hôm nay", (SUN, SUN))]
    assert _p("e bua nay cua hang ban duoc bao nhieu tien") == [("hôm nay", (SUN, SUN))]
    assert _p("Cho tôi biết dthu hqua.") == [("hôm qua", (date(2026, 10, 31), date(2026, 10, 31)))]
    assert _p("xem giup 7 ngay gan nhat cua hang ban dc bnhiu tien") == [("7 ngày gần nhất", (date(2026, 10, 26), SUN))]


def test_relative_weeks_months_year():
    assert _p("tuan roi ca sang ban duoc may don") == [("tuần trước", (date(2026, 10, 19), date(2026, 10, 25)))]
    assert _p("tuần này bán mấy ly") == [("tuần này", (date(2026, 10, 26), SUN))]
    assert _p("số đơn từ đầu nawm tới hết bữa nay là bao nhiêu") == [("từ đầu năm", (date(2026, 1, 1), SUN))]
    assert _p("Tháng này nhập bao nhiêu tiền") == [("tháng này", (date(2026, 11, 1), SUN))]
    assert _p("tháng trước bán bao nhiêu") == [("tháng trước", (date(2026, 10, 1), date(2026, 10, 31)))]


def test_this_month_vs_previous_same_days():
    got = _p("doanh thu tu dau thang nay den het hom nay tang hay giam bn % so vs cung ky thang roi", date(2026, 3, 31))
    assert got == [("tháng này", (date(2026, 3, 1), date(2026, 3, 31))),
                   ("tháng trước cùng số ngày", (date(2026, 2, 1), date(2026, 2, 28)))]


def test_state_until_end_of_today_is_cumulative():
    assert _p("hôm nay kho còn tồn bao nhiêu lon coca-cola lon lúc cuối ngày") == [("đến hết hôm nay (cộng dồn từ đầu dữ liệu)", (None, SUN))]
    assert _p("Đến hết ngày 09/07/2026, số tiền khách còn thiếu là bao nhiêu?") == [
        ("đến hết 2026-07-09 (cộng dồn từ đầu dữ liệu)", (None, date(2026, 7, 9)))]


def test_explicit_periods_are_labeled():
    assert _p("dthu thang 2/2025 bnhiu") == [("tháng 2/2025", (date(2025, 2, 1), date(2025, 2, 28)))]
    assert _p("ngày 14/06/2026 giá bao nhiêu") == [("ngày 14/06/2026", (date(2026, 6, 14), date(2026, 6, 14)))]


def test_from_jan_first_is_ytd_and_bare_nay_is_not_today():
    assert _p("Tính từ ngày 1/1 đến hết hôm nay, doanh thu năm nay là bao nhiêu?") == [("từ đầu năm", (date(2026, 1, 1), SUN))]
    got = _p("Theo tồn kho ngày 25/05/2026, có mấy lô hàng còn tồn sẽ hết hạn từ nay đến hết ngày 22/09/2026?")
    assert all(not lbl.startswith("đến hết hôm nay") for lbl, _ in got)


def test_customer_questions_flagged_when_every_sale_is_walk_in():
    from datetime import date

    from datamate.sales import Sales
    from datamate.unanswerable import capability_flags
    from tests.test_sales import PROFILE, tables
    t = tables()
    t["So"]["Khách"] = "khách lẻ"
    s = Sales(t, PROFILE, date(2025, 3, 31))
    assert capability_flags("bao nhiêu khách mua từ 2 đơn trở lên", s) == ["no_data:customer"]
    assert capability_flags("bao nhiêu khách mua từ 2 đơn trở lên", Sales(tables(), PROFILE, date(2025, 3, 31))) == []


def test_capability_flags_trust_books_the_library_cannot_read():
    from datetime import date

    import pandas as pd

    from datamate.sales import Sales
    from datamate.unanswerable import capability_flags
    from tests.test_sales import PROFILE, tables
    s = Sales(tables(), PROFILE, date(2025, 3, 31))
    assert capability_flags("khách nào còn nợ nhiều nhất", s) == ["no_data:debt"]
    t = tables()
    t["Sổ nợ"] = pd.DataFrame({"Khách": ["Lan"], "Nợ": [100000], "Đã trả": [0]})
    assert capability_flags("khách nào còn nợ nhiều nhất", Sales(t, PROFILE, date(2025, 3, 31))) == []


def test_lots_flag_not_raised_by_han_dung_meaning_due_exactly():
    from datetime import date

    from datamate.sales import Sales
    from datamate.unanswerable import capability_flags
    from tests.test_sales import PROFILE, tables
    s = Sales(tables(), PROFILE, date(2025, 3, 31))
    assert capability_flags("có mấy đơn tới hạn trả, hạn đúng hôm nay không tính", s) == []
    assert capability_flags("có mấy lô hàng sắp hết hạn dùng", s) == ["no_data:lots"]
    assert capability_flags("co may lo hang sap het han dung", s) == ["no_data:lots"]
