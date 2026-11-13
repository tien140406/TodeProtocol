import subprocess
import sys
from datetime import date

import pandas as pd

from datamate.linking import EntityHit
from datamate.llm import candidate_seed, extract_code
from datamate.prompt import build_messages
from tests.test_linking import shop


def test_seed_stable_across_processes():
    cmd = [sys.executable, "-c", "from datamate.llm import candidate_seed; print(candidate_seed('q_x', 3))"]
    a = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    b = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    assert a == b == f"{candidate_seed('q_x', 3)}\n"
    assert candidate_seed("q_x", 3) != candidate_seed("q_x", 4)


def test_extract_code_from_fenced_reply():
    reply = "Giải thích...\n```python\ndef answer(tables, periods, as_of):\n    return 1\n```\nxong"
    assert extract_code(reply).startswith("def answer(")
    assert extract_code("def answer(tables, periods, as_of):\n    return 1") .startswith("def answer(")
    assert extract_code("không có code") is None


def test_build_messages_layout():
    b = shop({"SoBanHang": pd.DataFrame({"Hàng": ["Trà chanh (M)"], "Tiền": [1000]})}, readme="# Dữ liệu biz_x\nREADME-MARK")
    msgs = build_messages("doanh thu trà chanh tháng này", date(2026, 7, 9), b, "RULEBOOK-MARK",
                          fewshots=[{"question": "FS-Q", "code": "FS-CODE"}],
                          hits=[EntityHit("SoBanHang", "Hàng", "Trà chanh (M)", 100)], flags=["missing:stock"])
    assert msgs[0]["role"] == "system" and "RULEBOOK-MARK" in msgs[0]["content"]
    assert "def answer(tables, periods, as_of)" in msgs[0]["content"]
    user = msgs[-1]["content"]
    for part in ["README-MARK", "SoBanHang", "Trà chanh (M)", "2026-07-09", "doanh thu trà chanh tháng này", "FS-CODE", "missing:stock"]:
        assert part in user
    # the system prompt must not depend on the question (prefix caching)
    msgs2 = build_messages("câu khác", date(2025, 1, 1), b, "RULEBOOK-MARK", [], [], [])
    assert msgs2[0] == msgs[0]


def test_prompt_carries_normalized_question():
    b = shop({"So": pd.DataFrame({"Hàng": ["a", "b", "c"]})})
    user = build_messages("Cho tôi biết dthu hqua.", date(2026, 7, 9), b, "RB", [], [], [])[-1]["content"]
    assert "Cho tôi biết dthu hqua." in user and "doanh thu hôm qua" in user


def test_contract_warns_about_datetime_vs_date():
    from datamate.prompt import CONTRACT
    assert ".dt.date" in CONTRACT


def test_contract_offers_sql_helper():
    from datamate.prompt import CONTRACT
    assert "sql(" in CONTRACT


def test_prompt_shows_expected_type():
    b = shop({"So": pd.DataFrame({"Hàng": ["a", "b", "c"]})})
    user = build_messages("q", date(2026, 7, 9), b, "RB", [], [], [], expected_type="percent")[-1]["content"]
    assert "Kiểu đáp án dự kiến: percent" in user


def test_contract_states_whole_order_exclusion_and_walk_in_customers():
    from datamate.prompt import CONTRACT
    assert "cả đơn" in CONTRACT and "khách lẻ" in CONTRACT.lower()


def test_prompt_shows_resolved_periods():
    b = shop({"So": pd.DataFrame({"Hàng": ["a", "b", "c"]})})
    user = build_messages("Cho tôi biết dthu hqua.", date(2026, 11, 1), b, "RB", [], [], [])[-1]["content"]
    assert "hôm qua: 2026-10-31 .. 2026-10-31" in user


def test_contract_shows_period_unpacking_and_verbatim_values():
    from datamate.prompt import CONTRACT
    assert "s, e = periods.yesterday(as_of)" in CONTRACT
    assert "nguyên văn" in CONTRACT


def test_prompt_normalization_protects_shop_names():
    b = shop({"So": pd.DataFrame({"Hàng": ["Laf Coffee sữa", "Trà đào", "Bạc xỉu"]})})
    user = build_messages("doanh thu laf coffee sữa hqua", date(2026, 11, 1), b, "RB", [], [], [])[-1]["content"]
    assert "laf coffee sữa hôm qua" in user  # 'laf' is a shop word here, not telex for 'là'


def test_sales_section_lists_only_recorded_columns():
    from datetime import date as _d
    import pandas as pd
    from datamate.prompt import sales_doc
    from datamate.sales import Sales
    so = pd.DataFrame({"Mã": ["A"], "Ngày": pd.to_datetime(["2025-03-01"]), "Hàng": ["x"], "SL": [1], "Tiền": [10]})
    prof = {"lines": {"table": "So", "order_id": "Mã", "product": "Hàng", "qty": "SL", "amount": "Tiền"},
            "date": {"table": "So", "column": "Ngày"}}
    doc = sales_doc(Sales({"So": so}, prof, _d(2025, 3, 31)))
    assert "sales.valid(s, e)" in doc and "Cột: order, date, day, product, code, qty, base_qty, amount, walk_in, status" in doc
    assert "Shop không ghi: customer, staff, payment" in doc


def test_schema_marks_order_level_amounts_and_prints_small_tables_whole():
    import pandas as pd
    from datamate.loader import Business, Table, order_level_columns, schema_summary
    n = 40
    lines = pd.DataFrame({"Mã đơn": [f"O{i // 2}" for i in range(2 * n)], "Hàng": ["a", "b"] * n,
                          "Thành tiền": range(2 * n), "Phí ship": [10 + i // 2 for i in range(2 * n)], "_source": "f"})
    assert order_level_columns(lines) == ["Phí ship"]
    units = pd.DataFrame({"Hàng": [f"h{i}" for i in range(5)], "Hệ số": [6, 12, 24, 10, 20], "_source": "f"})
    b = Business("b", "", {"So": Table("So", lines, list(lines.columns)), "QD": Table("QD", units, list(units.columns))}, None, None)
    text = schema_summary(b)
    assert "KHÔNG cộng theo dòng" in text.split("`Phí ship`")[1].splitlines()[0]
    assert "h4" in text  # the 5-row table is shown whole


def test_abbreviations_for_much_and_stocking_up():
    from datamate.linking import normalize_question
    assert "nhiều nhất" in normalize_question("sp nào bán nhiu nhất")
    assert "nhiêu" in normalize_question("hqua bán đc nhiu")  # "how much", not "many"
    assert "nhập hàng" in normalize_question("tháng này cất hàng bao nhiêu tiền")


def test_catalog_tables_are_listed_in_the_sales_doc():
    from datetime import date

    import pandas as pd
    from datamate.prompt import catalogs, sales_doc
    from datamate.sales import Sales
    so = pd.DataFrame({"Mã đơn": [f"O{i}" for i in range(30)], "Ngày": pd.to_datetime(["2025-03-01"] * 30),
                       "Hàng": ["Bỉm A", "Sữa B", "Sữa C"] * 10, "SL": [1] * 30, "Tiền": [10] * 30})
    cat = pd.DataFrame({"Tên hàng": ["Bỉm A", "Sữa B", "Sữa C"], "Hãng": ["X", "Y", "Y"], "Số / Size": ["L", "2", "3"]})
    nhap = pd.DataFrame({"Hàng": ["Bỉm A", "Sữa B", "Sữa C"], "SL nhập": [5, 6, 7], "Giá nhập": [1, 2, 3]})
    p = {"lines": {"table": "So", "order_id": "Mã đơn", "product": "Hàng", "qty": "SL", "amount": "Tiền"},
         "date": {"table": "So", "column": "Ngày"}}
    s = Sales({"So": so, "DanhMuc": cat, "NhapHang": nhap}, p, date(2025, 3, 31))
    assert list(catalogs(s)) == ["DanhMuc"]  # the purchase book matches item names too but is no product list
    assert "`Số / Size`" in sales_doc(s)
