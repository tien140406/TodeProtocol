import pandas as pd

from datamate.loader import Business, Table
from datamate.profile import validate_profile
from datamate.readme_profile import classify_status, readme_columns, readme_profile

README = """# Dữ liệu biz_x

## File
- `Don.xlsx` (xlsx)

## Cột trong `Don.xlsx`
- **Mã HĐ**: mã đơn
- **Ngày**: ngày bán
- **TT**: trạng thái đơn
- **Khách**: tên khách (Khách lẻ nếu không lưu)
- **Hàng**: tên hàng
- **SL**: số lượng ghi theo đơn vị của dòng
- **ĐVT**: đơn vị tính
- **Tiền**: thành tiền sau giảm
- **Ghi chú**: ghi chú

## Cột trong `QD.xlsx`, sheet `QuyDoi`
- **Hàng**: tên hàng
- **ĐV lớn**: đơn vị lớn (thùng, hộp...)
- **Hệ số**: hệ số: số đơn vị cơ bản trong 1 đơn vị lớn

## Quy ước
- **Trả hàng**: tên hàng: không phải một cột
"""


def biz(readme=README):
    don = pd.DataFrame({"Mã HĐ": ["A", "A", "B", "C", "D"], "Ngày": pd.to_datetime(["2025-03-01"] * 5),
                        "TT": ["Hoàn thành", "Hoàn thành", "Đã huỷ", "Hoàn thành", "Hoàn thành"],
                        "Khách": ["An", "An", "Khách lẻ", "An", "An"], "Hàng": ["x", "y", "x", "x", "x"],
                        "SL": [1, 2, 1, 1, 1], "ĐVT": ["cái", "thùng", "cái", "cái", "cái"],
                        "Tiền": [10, 20, 10, 10, 10], "Ghi chú": [None, "gấp", None, None, None],
                        "_source": "Don.xlsx|Sheet1"})  # 1 cancelled order in 4: a plausible shop for the audit
    qd = pd.DataFrame({"Hàng": ["y"], "ĐV lớn": ["thùng"], "Hệ số": [6], "_source": "QD.xlsx|QuyDoi"})
    tables = {k: Table(k, v, list(v.columns)) for k, v in {"Don": don, "QD__QuyDoi": qd}.items()}
    return Business("biz_x", readme, tables, None, None)


def test_readme_columns_only_from_column_sections():
    cols = readme_columns(README)
    assert ("Don.xlsx", None, "Mã HĐ", "ma don") in cols
    assert ("QD.xlsx", "QuyDoi", "Hệ số", "he so") in cols
    assert not any(c == "Trả hàng" for _, _, c, _ in cols)  # the 'Quy ước' bullets are not columns


def test_profile_from_readme_validates():
    b = biz()
    p = readme_profile(b)
    assert p["lines"] == {"table": "Don", "order_id": "Mã HĐ", "product": "Hàng", "product_code": None, "qty": "SL",
                          "unit": "ĐVT", "base_qty": None, "amount": "Tiền"}
    assert p["status"]["cancelled"] == ["Đã huỷ"] and p["status"]["completed"] == ["Hoàn thành"]
    assert p["customer"] == {"table": "Don", "name": "Khách", "walk_in": ["Khách lẻ"]}
    assert p["units"] == {"table": "QD__QuyDoi", "product": "Hàng", "unit": "ĐV lớn", "factor": "Hệ số"}
    assert validate_profile(p, b) == []


def test_order_level_table_uses_goods_value_of_the_order():
    readme = "## Cột trong `Don.xlsx`\n- **Mã HĐ**: mã đơn\n- **Ngày**: ngày bán\n- **Tiền**: tiền hàng của đơn: trước giảm giá\n"
    p = readme_profile(biz(readme))
    assert p["lines"] == {"table": "Don", "order_id": "Mã HĐ", "product": None, "qty": None, "amount": "Tiền"}


def test_unknown_readme_gives_no_profile():
    assert readme_profile(biz("# Dữ liệu\nbảng đơn hàng")) is None


def test_classify_status_leaves_unknown_values_for_the_validator():
    g = classify_status(["Giao thất bại", "Đang giao", "Đã trả hàng", "xong", "chờ duyệt"])
    assert g == {"cancelled": ["Giao thất bại"], "returned": ["Đã trả hàng"], "shipping": ["Đang giao"],
                 "completed": ["xong"]}


def test_file_name_template_in_readme_matches_monthly_files():
    readme = README.replace("`Don.xlsx`", "`Don_T<tháng>_<năm>.xlsx`")
    b = biz(readme)
    b.tables["Don"].df["_source"] = "Don_T10_2025.xlsx|Sheet1"
    b.tables["QD__QuyDoi"].df["Hàng"] = ["y"]  # 'Hàng' also in the catalog: only the file name tells the tables apart
    assert readme_profile(b)["lines"]["product"] == "Hàng"


def test_shop_sales_uses_the_readme_profile_without_calling_the_model(tmp_path):
    from datetime import date

    from datamate.profile import shop_sales

    class NoLLM:
        def complete(self, *a, **k):
            raise AssertionError("the README profile should be enough")

    s, probs = shop_sales(biz(), NoLLM(), tmp_path / "p.json", date(2025, 3, 31))
    assert s is not None and probs == [] and '"source": "readme"' in (tmp_path / "p.json").read_text(encoding="utf-8")


def test_readme_non_goods_lines_leave_revenue_and_rankings():
    from datetime import date

    from datamate.readme_profile import non_goods
    from datamate.sales import Sales
    readme = ('Mỗi dòng một mặt hàng. Sau các dòng hàng có thể có dòng không phải hàng: "Voucher" (TT âm), '
              '"Dùng <n> điểm", "Phí ship". Đơn ngồi lạnh có thêm dòng hàng "Phí phục vụ".')
    rx = non_goods(readme)
    assert len(rx) == 3  # 'Phí phục vụ' is a goods line ('dòng hàng'): it stays
    so = pd.DataFrame({"HĐ": ["A", "A", "A", "B"], "Ngày": pd.to_datetime(["2025-03-01"] * 4),
                       "Tên": ["Sữa", "Dùng 200 điểm", "Phí ship", "Sữa"], "SL": [1, 1, 1, 2], "TT": [100, -20, 15, 200]})
    prof = {"lines": {"table": "BH", "order_id": "HĐ", "product": "Tên", "qty": "SL", "amount": "TT"},
            "date": {"table": "BH", "column": "Ngày"}, "non_goods": rx}
    s = Sales({"BH": so}, prof, date(2025, 3, 31))
    assert s.revenue(date(2025, 3, 1), date(2025, 3, 31)) == 300 and s.best_sellers(date(2025, 3, 1), date(2025, 3, 31), k=5) == ["Sữa"]


def test_readme_unit_conversions_fill_the_missing_factors():
    from datetime import date

    from datamate.readme_profile import unit_factors
    from datamate.sales import Sales
    readme = ("- **Quy đổi đơn vị**: số lượng ghi theo đơn vị của dòng:\n  - Coca 330ml: 1 lốc = 6 lon\n"
              "- **Hàng theo bó**: Ống D32 cây 4m, Ống D50 cây 4m bán theo bó, 1 bó = 10 cây; khách lấy nguyên bó thì sổ ghi số bó.")
    uf = unit_factors(readme)
    assert uf == [["Coca 330ml", "lốc", 6.0], ["Ống D32 cây 4m", "bó", 10.0], ["Ống D50 cây 4m", "bó", 10.0]]
    so = pd.DataFrame({"HĐ": ["A", "B"], "Ngày": pd.to_datetime(["2025-03-01"] * 2), "Tên": ["Ống D32 cây 4m", "Coca 330ml"],
                       "SL": [2, 1], "ĐVT": ["bó", "lon"], "TT": [200, 10]})
    prof = {"lines": {"table": "BH", "order_id": "HĐ", "product": "Tên", "qty": "SL", "unit": "ĐVT", "amount": "TT"},
            "date": {"table": "BH", "column": "Ngày"}, "readme_units": uf}
    assert Sales({"BH": so}, prof, date(2025, 3, 31)).df["base_qty"].tolist() == [20, 1]
