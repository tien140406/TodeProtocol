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
