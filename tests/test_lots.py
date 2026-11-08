from datetime import date

import pandas as pd

from datamate.direct import route
from datamate.sales import Sales


def shop():
    don = pd.DataFrame({"MaHD": ["H1", "H2", "H3"], "Ngay": pd.to_datetime(["2026-06-01", "2026-06-05", "2026-06-07"]),
                        "MaHang": ["A", "A", "B"], "Ten": ["Siro A", "Siro A", "Kem B"], "SL": [2, 1, 1], "Tien": [20, 10, 30],
                        "TT": ["xong", "huy", "xong"]})
    lo = pd.DataFrame({"MaLo": ["L1", "L2", "L3"], "MaHang": ["A", "A", "B"],
                       "HanSuDung": pd.to_datetime(["2026-07-10", "2026-09-01", "2026-08-01"]),
                       "SL nhập (ĐVT cơ bản)": [3, 5, 1], "MaPhieuNhap": ["P1", "P1", "P2"]})
    phieu = pd.DataFrame({"MaPhieuNhap": ["P1", "P2"], "NgayNhap": pd.to_datetime(["2026-05-01", "2026-05-02"])})
    nhap = pd.DataFrame({"MaLo": ["L1", "L2", "L3"], "SL": [3, 5, 1], "DonGiaNhap": [4, 4, 9]})
    phanbo = pd.DataFrame({"MaHD": ["H1", "H2", "H3"], "MaLo": ["L1", "L1", "L3"], "SL quy đổi": [2, 1, 1], "SL trả": [0, 0, 0]})
    prof = {"lines": {"table": "Don", "order_id": "MaHD", "product": "Ten", "product_code": "MaHang", "qty": "SL", "amount": "Tien"},
            "date": {"table": "Don", "column": "Ngay"},
            "status": {"table": "Don", "column": "TT", "cancelled": ["huy"], "returned": [], "shipping": [], "completed": ["xong"]}}
    return Sales({"Don": don, "Lo": lo, "Phieu": phieu, "Nhap": nhap, "PhanBo": phanbo}, prof, date(2026, 6, 30))


def test_lots_left_and_expiry_questions():
    s = shop()
    left = s.lots.left(date(2026, 6, 30)).set_index(s.lots.left(date(2026, 6, 30)).index)
    assert left.loc["L1", "left"] == 1 and left.loc["L3", "left"] == 0  # the cancelled order (H2) took nothing from L1
    d = date(2026, 6, 30)
    assert route("lô Siro A gần hết hạn nhất có hạn dùng ngày nào", d, s.at(d))["answer"] == "2026-07-10"
    r = route("tiền vốn ở các lô còn tồn có hạn dùng từ 30/06/2026 đến hết 30/09/2026", d, s.at(d))
    assert r["answer"] == 24  # L1: 1 x 4, L2: 5 x 4; L3 sold out
