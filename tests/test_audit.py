from datetime import date

import pandas as pd

from datamate.audit import audit, repair
from datamate.sales import Sales
from tests.test_linking import shop

AS_OF = date(2025, 3, 31)


def biz():
    n = 40
    so = pd.DataFrame({"Mã": [f"O{i}" for i in range(n)], "Ngày": pd.to_datetime(["2025-03-01"] * n),
                       "Hàng": ["a", "b"] * (n // 2), "SL": [2] * n, "Đơn giá": [100] * n,
                       "Thành tiền": [190] * n,                 # 5% line discount
                       "Tổng đơn": [215] * n,                   # + delivery: not the line amount
                       "Ngày giao": pd.to_datetime(["2025-03-02"] * n)})
    return shop({"So": so})


PROFILE = {"lines": {"table": "So", "order_id": "Mã", "product": "Hàng", "qty": "SL", "amount": "Thành tiền"},
           "date": {"table": "So", "column": "Ngày"}}


def test_right_profile_passes():
    b = biz()
    assert audit(Sales({k: t.df for k, t in b.tables.items()}, PROFILE, AS_OF), b) == []


def test_wrong_amount_column_is_caught_and_repaired():
    b = biz()
    bad = {**PROFILE, "lines": {**PROFILE["lines"], "amount": "Tổng đơn"}}
    assert any(p.startswith("amount") for p in audit(Sales({k: t.df for k, t in b.tables.items()}, bad, AS_OF), b))
    s, fixed, probs = repair(bad, b, AS_OF)
    assert s is not None and probs == [] and fixed["lines"]["amount"] == "Thành tiền"


def test_unrepairable_profile_gives_no_sales():
    b = biz()
    b.tables["So"].df["Ngày"] = pd.NaT          # no sale day anywhere, and 'Ngày giao' is no sale day either...
    b.tables["So"].df["Ngày giao"] = pd.NaT     # ...so nothing to repair with
    s, _, probs = repair(PROFILE, b, AS_OF)
    assert s is None and any(p.startswith("date") for p in probs)


def test_readme_description_rules_a_column_out_and_repair_takes_the_readme_amount():
    hd = pd.DataFrame({"Mã": [f"O{i}" for i in range(30)], "Ngày": pd.to_datetime(["2025-03-01"] * 30),
                       "TongTien": [215] * 30, "Giá trị hàng": [200] * 30})
    b = shop({"HD": hd})
    b.tables["HD"].descriptions.update({"TongTien": "số khách phải trả cho cả đơn (đã tính phí giao)",
                                        "Giá trị hàng": "tiền hàng của đơn: trước giảm giá của đơn"})
    bad = {"lines": {"table": "HD", "order_id": "Mã", "product": None, "qty": None, "amount": "TongTien"},
           "date": {"table": "HD", "column": "Ngày"}}
    s, fixed, probs = repair(bad, b, AS_OF)
    assert s is not None and probs == [] and fixed["lines"]["amount"] == "Giá trị hàng"
