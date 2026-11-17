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


def test_imports_spent_avg_price_and_top_supplier():
    lines = pd.DataFrame({"Mã": ["A"], "Hàng": ["Bia lon"], "SL": [1], "Tiền": [10]})
    orders = pd.DataFrame({"Mã": ["A"], "Ngày": pd.to_datetime(["2025-03-01"]), "TT": ["ok"]})
    nhap = pd.DataFrame({"Số phiếu": ["P1", "P2", "P3"], "Ngày nhập": pd.to_datetime(["2025-03-02", "2025-03-09", "2025-03-09"]),
                         "Tên mặt hàng": ["Bia lon"] * 3, "ĐVT": ["thùng"] * 3, "SL nhập": [2, 6, 1],
                         "Giá nhập": [100, 120, 999], "Thành tiền": [200, 720, 999], "Nhà cung cấp": ["Cty A", "Cty B", "Cty C"],
                         "Trạng thái": ["xong", "xong", "Đã hủy"]})
    prof = {"lines": {"table": "L", "order_id": "Mã", "product": "Hàng", "qty": "SL", "amount": "Tiền"},
            "orders": {"table": "O", "order_id": "Mã"}, "date": {"table": "O", "column": "Ngày"}}
    s = Sales({"L": lines, "O": orders, "SoNhapHang": nhap}, prof, AS_OF)
    assert route("tổng tiền nhập hàng tháng 3/2025 là bao nhiêu", AS_OF, s) == {"type": "number", "answer": 920}
    assert route("giá nhập bình quân một thùng Bia lon trong tháng 3/2025 là bao nhiêu", AS_OF, s) == \
        {"type": "number", "answer": 115}  # (200 + 720) / 8, cancelled receipt left out
    assert route("tháng 3/2025 nhà cung cấp nào được nhập nhiều tiền nhất", AS_OF, s) == {"type": "string", "answer": "Cty B"}


def test_gross_profit_and_stock_left():
    lines = pd.DataFrame({"Mã": ["A", "B"], "Hàng": ["Bia lon", "Bia lon"], "SL": [2, 1], "ĐVT": ["lon", "lon"],
                          "Giá vốn": [7, 7], "Tiền": [20, 10]})
    orders = pd.DataFrame({"Mã": ["A", "B"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-31"])})
    ton = pd.DataFrame({"Hàng hóa": ["Bia lon"], "Đơn vị tính": ["lon"], "Tồn cuối": [40]})
    prof = {"lines": {"table": "L", "order_id": "Mã", "product": "Hàng", "qty": "SL", "unit": "ĐVT", "amount": "Tiền"},
            "orders": {"table": "O", "order_id": "Mã"}, "date": {"table": "O", "column": "Ngày"}}
    s = Sales({"L": lines, "O": orders, "TonKho": ton}, prof, AS_OF)
    assert route("tháng 3/2025 lãi gộp của cửa hàng là bao nhiêu", AS_OF, s) == {"type": "number", "answer": 9}  # 30 - 3x7
    assert route("tồn kho Bia lon cuối ngày hôm nay là bao nhiêu lon", AS_OF, s) == {"type": "number", "answer": 40}
    assert route("tồn kho Bia lon cuối ngày 15/03/2025 là bao nhiêu lon", AS_OF, s) is None  # snapshot = end of data only


def test_remaining_debt_column_named_by_the_readme_answers_only_from_the_end_of_the_data():
    from datetime import date

    import pandas as pd
    import pytest

    from datamate.readme_profile import debt_columns
    from datamate.sales import Sales
    readme = "- **Còn nợ**: **Nợ** là số khách còn nợ của đơn, tính đến hết ngày cuối dữ liệu."
    hd = pd.DataFrame({"Mã": ["A", "B", "C"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-05", "2025-03-09"]),
                       "Giá trị hàng": [100, 200, 300], "Nợ": [0, 50, 120], "Khách": ["An", "Bình", "Khách lẻ"]})
    prof = {"lines": {"table": "HD", "order_id": "Mã", "product": None, "qty": None, "amount": "Giá trị hàng"},
            "date": {"table": "HD", "column": "Ngày"}, "customer": {"table": "HD", "name": "Khách", "walk_in": ["Khách lẻ"]},
            "debt_cols": debt_columns(readme)}
    d = Sales({"HD": hd}, prof, date(2025, 3, 31)).debt
    assert d is not None and d.total_owed(date(2025, 3, 31)) == 170  # walk-in debt counts in the total
    with pytest.raises(LookupError):
        d.total_owed(date(2025, 3, 6))  # before the end of the data: no payment history to go back with


def test_debt_state_written_in_a_note():
    from datetime import date

    import pandas as pd

    from datamate.debt import _note_left
    from datamate.readme_profile import debt_columns
    from datamate.sales import Sales
    assert _note_left("nợ 1415k, khách ck đủ rồi") == 0 and _note_left("đã đưa 500k, còn thiếu 1tr2") == 1_200_000
    assert _note_left(None) == 0 and _note_left("khách hẹn tuần sau") is None
    assert _note_left("ck 139k, thiếu lại 162 nghìn") == 162_000 and _note_left("trả 259k, nợ 449.500đ") == 449_500
    assert _note_left("nợ cả đơn", 300_000) == 300_000 and _note_left("đưa trước 236k, còn lại ghi sổ", 300_000) == 64_000
    readme = "- **Còn nợ**: ghi chú nợ ở **Note** là tình trạng của đơn tính đến hết ngày cuối dữ liệu."
    hd = pd.DataFrame({"Mã": ["A", "B", "C"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-05", "2025-03-09"]),
                       "Tiền": [100, 200, 300], "Note": [None, "nợ 200k, đã trả đủ", "còn thiếu 50k"]})
    prof = {"lines": {"table": "HD", "order_id": "Mã", "product": None, "qty": None, "amount": "Tiền"},
            "date": {"table": "HD", "column": "Ngày"}, "debt_cols": debt_columns(readme)}
    d = Sales({"HD": hd}, prof, date(2025, 3, 31)).debt
    assert d is not None and d.total_owed(date(2025, 3, 31)) == 50_000
