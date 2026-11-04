from datetime import date

import pandas as pd

from datamate.direct import route
from datamate.sales import Sales

AS_OF = date(2025, 3, 31)


def shop():
    lines = pd.DataFrame({"Mã": ["A", "B", "C", "D"], "Hàng": ["x"] * 4, "SL": [1] * 4, "Tiền": [100, 200, 300, 50]})
    orders = pd.DataFrame({"Mã": ["A", "B", "C", "D"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-05", "2025-03-10", "2025-03-10"]),
                           "Khách": ["An", "Bình", "An", "Chi"], "TT": ["ok", "ok", "ok", "huy"],
                           "PTTT": ["Ghi nợ", "Tiền mặt", "Ghi nợ", "Ghi nợ"], "Phải thu": [100, 200, 300, 50]})
    pay = pd.DataFrame({"Số HĐ": ["A", "A", "B", "C"], "Thời gian": pd.to_datetime(["2025-03-01", "2025-03-20", "2025-03-05", "2025-03-25"]),
                        "Tiền": [40, 30, 200, 100]})
    prof = {"lines": {"table": "L", "order_id": "Mã", "product": "Hàng", "qty": "SL", "amount": "Tiền"},
            "orders": {"table": "O", "order_id": "Mã"}, "date": {"table": "O", "column": "Ngày"},
            "status": {"table": "O", "column": "TT", "cancelled": ["huy"], "returned": [], "shipping": [], "completed": ["ok"]},
            "customer": {"table": "O", "name": "Khách", "walk_in": []}, "payment": {"table": "O", "column": "PTTT"}}
    return Sales({"L": lines, "O": orders, "TT": pay}, prof, AS_OF)


def test_debt_left_debtors_and_collections():
    s = shop()
    d = s.debt
    assert d.total_owed(date(2025, 3, 15)) == 60 + 300  # A paid 40 of 100; C nothing yet; D cancelled
    assert d.total_owed(date(2025, 3, 31)) == 30 + 200
    assert d.collected(date(2025, 3, 1), date(2025, 3, 31)) == 130  # A's 30 later + C's 100; A's 40 was paid at purchase
    assert d.added(date(2025, 3, 1), date(2025, 3, 31)) == 60 + 300
    assert route("tính đến hết ngày 15/03/2025, khách còn nợ cửa hàng tổng cộng bao nhiêu tiền", AS_OF, s) == \
        {"type": "number", "answer": 360}
    assert route("đến hết ngày 15/03/2025 có bao nhiêu khách còn nợ cửa hàng", AS_OF, s) == {"type": "number", "answer": 1}
    assert route("tháng 3/2025 cửa hàng thu được bao nhiêu tiền khách trả nợ", AS_OF, s) == {"type": "number", "answer": 130}
