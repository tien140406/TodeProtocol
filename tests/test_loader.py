import sqlite3
from datetime import date, datetime
from pathlib import Path

import openpyxl
import pandas as pd

from datamate.loader import load_business, schema_summary


def make_xlsx(path: Path, sheets: dict[str, list[list]]):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    wb.save(path)


def make_shop(tmp_path: Path, readme: str = "# Dữ liệu shop\n") -> Path:
    d = tmp_path / "shop_x"
    d.mkdir()
    (d / "README.md").write_text(readme, encoding="utf-8")
    return d


README_SALES = """# Dữ liệu biz
## Cột trong `SoBanHang.xlsx`
- **Hàng**: tên hàng
- **so_luong**: số lượng
- **Unit**: đơn vị tính
- **Trị giá**: thành tiền sau giảm
- **Ngày giao dịch**: ngày bán

## Quy ước
- Dữ liệu có đến hết 31/08/2026.
"""


def test_two_row_header_and_footer(tmp_path):
    d = make_shop(tmp_path, README_SALES)
    make_xlsx(d / "SoBanHang.xlsx", {"Thang 02 2026": [
        ["Hàng", None, "Tiền", None, None],
        ["Hàng", "so_luong", "Unit", "Trị giá", "Ngày giao dịch"],
        ["Trà chanh (M)", 3, "ly", "75.000đ", "01/02/2026"],
        ["Latte (L)", 2, "ly", "86k", 46054],
        ["Cộng", None, None, "161.000đ", None],
        ["Ghi chú: số liệu ghi tay", None, None, None, None],
    ]})
    b = load_business(d)
    df = b.tables["SoBanHang"].df
    assert list(df.columns[:5]) == ["Hàng", "so_luong", "Unit", "Trị giá", "Ngày giao dịch"]
    assert len(df) == 2
    assert df["Trị giá"].tolist() == [75000, 86000]
    assert [x.date() for x in df["Ngày giao dịch"]] == [date(2026, 2, 1), date(2026, 2, 1)]
    assert b.data_end == date(2026, 8, 31)


def test_monthly_sheets_concat(tmp_path):
    d = make_shop(tmp_path)
    hdr = ["Ngày", "Hàng", "Tiền"]
    make_xlsx(d / "SoSuaXe.xlsx", {"T7-2025": [hdr, ["01/07/2025", "bugi", 65000]],
                                   "T8-2025": [hdr, ["02/08/2025", "nhớt", 120000]]})
    t = load_business(d).tables["SoSuaXe"]
    assert len(t.df) == 2
    assert t.df["_source"].tolist() == ["SoSuaXe.xlsx|T7-2025", "SoSuaXe.xlsx|T8-2025"]


def test_monthly_files_concat(tmp_path):
    d = make_shop(tmp_path)
    hdr = ["Ngày", "Hàng", "Tiền"]
    make_xlsx(d / "BanHang_T1_2025.xlsx", {"Sheet1": [hdr, ["01/01/2025", "a", 1000]]})
    make_xlsx(d / "BanHang_T2_2025.xlsx", {"Sheet1": [hdr, ["01/02/2025", "b", 2000]]})
    make_xlsx(d / "SoBanHang_1.xlsx", {"S": [hdr, ["01/03/2025", "c", 3000]]})
    make_xlsx(d / "SoBanHang_2026.xlsx", {"S": [hdr, ["01/03/2026", "d", 4000]]})
    tables = load_business(d).tables
    assert set(tables) == {"BanHang", "SoBanHang"}
    assert len(tables["BanHang"].df) == 2 and len(tables["SoBanHang"].df) == 2


def test_different_headers_same_stem_split_by_sheet(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "QuanLy.xlsx", {"DanhMuc": [["Tên hàng", "Nhóm"], ["a", "sữa"]],
                                  "KhachHang": [["Tên khách", "Ngày đăng ký"], ["An", "01/01/2025"]]})
    assert set(load_business(d).tables) == {"QuanLy__DanhMuc", "QuanLy__KhachHang"}


def test_date_without_year_uses_sheet_year(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "So.xlsx", {"T7-2025": [["Ngày", "Tiền"], ["05/07", 1000], ["06/07", 2000]]})
    df = load_business(d).tables["So"].df
    assert df["Ngày"].iloc[0].date() == date(2025, 7, 5)


def test_csv_with_bom_and_mixed_dates(tmp_path):
    d = make_shop(tmp_path)
    (d / "don_hang.csv").write_text(
        "﻿Số KH,NgayBan,Tổng bill,Phone\nKH0114,1 thg 1 2025,22000,0901234567\n"
        "KH0065,45658,\"67,000\",0912345678\n,01/01/2025,102000,0987654321\n", encoding="utf-8")
    df = load_business(d).tables["don_hang"].df
    assert [x.date() for x in df["NgayBan"]] == [date(2025, 1, 1)] * 3
    assert df["Tổng bill"].tolist() == [22000, 67000, 102000]
    assert df["Phone"].tolist()[0] == "0901234567"  # leading zero kept
    assert pd.isna(df["Số KH"].tolist()[2])


def test_datetime_column_keeps_time(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "So.xlsx", {"S": [["Giờ", "Tiền"], [datetime(2026, 2, 1, 14, 5), 1], [datetime(2026, 2, 1, 6, 4), 2]]})
    df = load_business(d).tables["So"].df
    assert df["Giờ"].iloc[0] == pd.Timestamp(2026, 2, 1, 14, 5)


def test_int_price_column_stays_numeric(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "SoBanHang.xlsx", {"S": [["Hàng", "Giá lẻ"], ["a", 25000], ["b", 45000], ["c", 55000]]})
    df = load_business(d).tables["SoBanHang"].df
    assert pd.api.types.is_numeric_dtype(df["Giá lẻ"])
    assert df["Giá lẻ"].tolist() == [25000, 45000, 55000]


def test_sqlite_tables(tmp_path):
    d = make_shop(tmp_path)
    con = sqlite3.connect(d / "pos.sqlite")
    con.execute("create table orders (id text, order_date text, total integer)")
    con.execute("insert into orders values ('O1', '2025-03-05', 1000)")
    con.commit()
    con.close()
    df = load_business(d).tables["orders"].df
    assert df["order_date"].iloc[0].date() == date(2025, 3, 5)
    assert df["total"].iloc[0] == 1000


def test_data_start_from_largest_dated_table(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "SoBanHang.xlsx", {"S": [["Ngày", "Tiền"], ["05/03/2025", 1], ["10/03/2025", 2], ["01/04/2025", 3]]})
    make_xlsx(d / "KhachHang.xlsx", {"S": [["Tên", "Ngày sinh"], ["An", "01/01/1990"]]})
    assert load_business(d).data_start == date(2025, 3, 5)


def test_schema_summary_mentions_tables_and_columns(tmp_path):
    d = make_shop(tmp_path, README_SALES)
    make_xlsx(d / "SoBanHang.xlsx", {"S": [["Hàng", "so_luong", "Unit", "Trị giá", "Ngày giao dịch"],
                                           ["Trà chanh (M)", 3, "ly", "75.000đ", "01/02/2026"]]})
    s = schema_summary(load_business(d))
    assert "SoBanHang" in s and "Trị giá" in s and "thành tiền sau giảm" in s and "Trà chanh (M)" in s


def test_repeated_header_rows_dropped(tmp_path):
    d = make_shop(tmp_path)
    (d / "ct.csv").write_text("Mã bill,SoLuong\nB1,2\nMã bill,SoLuong\nB2,3\n", encoding="utf-8")
    df = load_business(d).tables["ct"].df
    assert df["SoLuong"].tolist() == [2, 3]


def test_imei_stays_text(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "So.xlsx", {"S": [["Máy", "IMEI"], ["iPhone 15", 356789012345678], ["Nokia", None]]})
    assert load_business(d).tables["So"].df["IMEI"].iloc[0] == "356789012345678"


def test_load_cached_reuses_pickle(tmp_path):
    from datamate.loader import load_cached
    d = make_shop(tmp_path)
    make_xlsx(d / "So.xlsx", {"S": [["Ngày", "Tiền"], ["05/03/2025", 1]]})
    cache = tmp_path / "cache"
    b1 = load_cached(d, cache)
    assert len(list(cache.glob("*.pkl"))) == 1
    (d / "So.xlsx").unlink()  # a second call must not touch the source files' contents
    make_xlsx(d / "So.xlsx", {"S": [["Ngày", "Tiền"], ["05/03/2025", 1]]})
    b2 = load_cached(d, cache)
    assert b2.tables["So"].df.equals(b1.tables["So"].df)


def test_load_all_parallel_isolates_failures(tmp_path):
    from datamate.loader import Business, load_all
    good = make_shop(tmp_path)
    make_xlsx(good / "So.xlsx", {"S": [["Ngày", "Tiền"], ["05/03/2025", 1]]})
    bad = tmp_path / "shop_bad"
    bad.mkdir()
    (bad / "So.xlsx").write_bytes(b"not a real xlsx")
    res = load_all([good, bad], tmp_path / "cache", workers=2)
    assert isinstance(res["shop_x"], Business) and res["shop_x"].tables["So"].df["Tiền"].tolist() == [1]
    assert isinstance(res["shop_bad"], Exception)
    assert load_all([good], tmp_path / "cache", workers=1)["shop_x"].tables["So"].df.equals(res["shop_x"].tables["So"].df)


def test_schema_summary_lists_every_value_of_small_columns(tmp_path):
    d = make_shop(tmp_path)
    statuses = ["đã xong"] * 50 + ["khách hủy"] * 5 + ["trả hàng"] * 3 + ["Đổi trả", "đang giao", "chờ", "lỗi"]
    make_xlsx(d / "So.xlsx", {"S": [["Trạng thái", "Tiền"]] + [[s, 1] for s in statuses]})
    s = schema_summary(load_business(d))
    for v in ["đã xong", "khách hủy", "trả hàng", "Đổi trả", "đang giao", "chờ", "lỗi"]:
        assert v in s


def test_true_false_flags_become_booleans(tmp_path):
    d = make_shop(tmp_path)
    make_xlsx(d / "Thuoc.xlsx", {"S": [["Mã", "Kê đơn"], ["T1", True], ["T2", "False"], ["T3", None]]})
    s = load_business(d).tables["Thuoc"].df["Kê đơn"]
    assert s.tolist()[:2] == [True, False] and s.isna().tolist()[2] and s.astype("boolean").sum() == 1


def _tables(**dfs):
    from datamate.loader import Table
    return {n: Table(n, df, list(df.columns)) for n, df in dfs.items()}


def test_alias_columns_staff_nickname_and_shorthand():
    from datamate.loader import add_alias_columns
    log = pd.DataFrame({"Thợ": ["a Đạt", "A.Đạt", "Đạt", "a An", "An", None],
                        "Hàng": ["IP13 128", "Kính 9D", "CL 9D", "IP13 128", "CL 9D", "CL 9D"]})
    roster = pd.DataFrame({"Họ tên": ["Hà Loan Đạt", "Đàm Lan An"], "Hoa hồng (%)": [30, 25]})
    short = pd.DataFrame({"Ghi tắt": ["IP13 128", "CL 9D"], "Tên hàng": ["iPhone 13 128GB", "Kính 9D"],
                          "Loại": ["máy mới", "phụ kiện"]})
    t = _tables(So=log, Tho=roster, GhiTat=short)
    add_alias_columns(t)
    df = t["So"].df
    assert df["Thợ (họ tên)"].tolist()[:5] == ["Hà Loan Đạt"] * 3 + ["Đàm Lan An"] * 2
    assert pd.isna(df["Thợ (họ tên)"].iloc[5])
    assert df["Hàng (Tên hàng)"].tolist() == ["iPhone 13 128GB", "Kính 9D", "Kính 9D", "iPhone 13 128GB", "Kính 9D", "Kính 9D"]
    assert df["Hàng (Loại)"].iloc[0] == "máy mới"
    assert list(t["Tho"].df.columns) == ["Họ tên", "Hoa hồng (%)"]


def test_alias_columns_leave_unrelated_books_alone():
    from datamate.loader import add_alias_columns
    log = pd.DataFrame({"NV": ["NV01", "NV02", "NV01"], "Khách": ["Lan", "Minh", "Lan"]})
    roster = pd.DataFrame({"Họ tên": ["Trần Văn Hùng", "Lê Thị Mai"]})
    t = _tables(Ban=log, NhanVien=roster)
    add_alias_columns(t)
    assert list(t["Ban"].df.columns) == ["NV", "Khách"]
