from datetime import date

import pandas as pd
import pytest

from datamate.sales import Sales

AS_OF = date(2025, 3, 31)
PROFILE = {
    "lines": {"table": "So", "order_id": "Mã đơn", "product": "Hàng", "qty": "SL", "unit": "ĐVT", "amount": "Thành tiền"},
    "date": {"table": "So", "column": "Ngày"},
    "status": {"table": "So", "column": "TT", "cancelled": ["hủy"], "returned": ["trả hàng"], "shipping": ["đang giao"],
               "completed": ["xong"]},
    "returns": {"negative_qty": True},
    "customer": {"table": "So", "name": "Khách", "walk_in": ["khách lẻ"]},
    "units": {"table": "QD", "product": "Tên", "unit": "ĐV lớn", "factor": "Hệ số"},
}


def tables():
    so = pd.DataFrame([
        # O1: two lines, second line has blank order-level cells (rulebook §8: same as the first line)
        ["O1", pd.Timestamp("2025-03-01 08:00"), "xong", "An", "Cà phê", 2, "ly", 50000],
        ["O1", None, None, None, "Trà đào", 1, "ly", 30000],
        # O2: duplicated identical line -> counted once
        ["O2", pd.Timestamp("2025-03-02"), "đang giao", "Bình", "Cà phê", 1, "ly", 25000],
        ["O2", pd.Timestamp("2025-03-02"), "đang giao", "Bình", "Cà phê", 1, "ly", 25000],
        # O3 cancelled
        ["O3", pd.Timestamp("2025-03-02"), "hủy", "An", "Cà phê", 5, "ly", 125000],
        # O4 partially returned via a negative line -> whole order excluded
        ["O4", pd.Timestamp("2025-03-03"), "xong", "Chi", "Trà đào", 2, "ly", 60000],
        ["O4", pd.Timestamp("2025-03-03"), "xong", "Chi", "Trà đào", -1, "ly", -30000],
        # O5 sold in a big unit (1 hộp = 6 cái)
        ["O5", pd.Timestamp("2025-03-03"), "xong", "khách lẻ", "Bánh", 1, "hộp", 90000],
        # O6 after as_of: not happened yet
        ["O6", pd.Timestamp("2025-04-02"), "xong", "An", "Cà phê", 3, "ly", 75000],
        # O7 previous month
        ["O7", pd.Timestamp("2025-02-10"), "xong", "Bình", "Trà đào", 4, "ly", 120000],
    ], columns=["Mã đơn", "Ngày", "TT", "Khách", "Hàng", "SL", "ĐVT", "Thành tiền"])
    qd = pd.DataFrame({"Tên": ["Bánh"], "ĐV lớn": ["hộp"], "Hệ số": [6]})
    return {"So": so, "QD": qd}


@pytest.fixture
def s():
    return Sales(tables(), PROFILE, AS_OF)


MARCH = (date(2025, 3, 1), date(2025, 3, 31))


def test_revenue_excludes_cancelled_returned_duplicates_and_future(s):
    assert s.revenue(*MARCH) == 50000 + 30000 + 25000 + 90000


def test_order_count_and_avg_order_value(s):
    assert s.order_count(*MARCH) == 3  # O1, O2, O5
    assert s.avg_order_value(*MARCH) == 65000  # 195000 / 3


def test_qty_in_base_units_and_best_sellers(s):
    assert s.qty(*MARCH, product="Bánh") == 6
    assert s.qty(*MARCH, product="Cà phê") == 3  # 2 (O1) + 1 (O2 counted once)
    assert s.best_sellers(*MARCH, k=2) == ["Bánh", "Cà phê"]


def test_cancel_rate_counts_every_order_in_period(s):
    assert s.cancel_rate(*MARCH) == 20.0  # O3 of O1..O5 (all statuses)


def test_growth_vs_previous_month(s):
    assert s.growth(MARCH, (date(2025, 2, 1), date(2025, 2, 28))) == pytest.approx(62.5)  # 195000 vs 120000


def test_top_day_and_daily_revenue(s):
    assert s.top_day(*MARCH) == date(2025, 3, 3)  # 90000 on 03/03 beats 80000 on 01/03
    assert s.revenue_by("day", *MARCH)[date(2025, 3, 2)] == 25000


def test_walk_in_customers_are_not_customers(s):
    assert s.revenue_by("customer", *MARCH) == {"An": 80000, "Bình": 25000}


def test_order_level_table_joined_by_order_id():
    lines = pd.DataFrame({"ma": ["A", "A", "B"], "hang": ["x", "y", "x"], "sl": [1, 1, 2], "tien": [10, 20, 40]})
    orders = pd.DataFrame({"ma": ["A", "B"], "ngay": pd.to_datetime(["2025-03-05", "2025-03-06"]), "tt": ["ok", "huy"]})
    prof = {"lines": {"table": "L", "order_id": "ma", "product": "hang", "qty": "sl", "amount": "tien"},
            "orders": {"table": "O", "order_id": "ma"},
            "date": {"table": "O", "column": "ngay"},
            "status": {"table": "O", "column": "tt", "cancelled": ["huy"], "returned": [], "shipping": [], "completed": ["ok"]}}
    s = Sales({"L": lines, "O": orders}, prof, AS_OF)
    assert s.revenue(*MARCH) == 30 and s.order_count(*MARCH) == 1


def test_no_order_id_means_each_row_is_one_record():
    so = pd.DataFrame({"Ngày": pd.to_datetime(["2025-03-01", "2025-03-01", "2025-03-02"]), "Hàng": ["a", "a", "b"],
                       "SL": [1, 1, 2], "Tiền": [10, 10, 30]})
    prof = {"lines": {"table": "So", "order_id": None, "product": "Hàng", "qty": "SL", "amount": "Tiền"},
            "date": {"table": "So", "column": "Ngày"}}
    s = Sales({"So": so}, prof, AS_OF)
    assert s.revenue(*MARCH) == 50 and s.order_count(*MARCH) == 3  # identical rows are two sales here (§8)


def test_order_level_table_only():
    hd = pd.DataFrame({"Mã": ["A", "B", "C"], "Ngày": pd.to_datetime(["2025-03-01"] * 3), "TT": ["ok", "huy", "ok"],
                       "Tiền hàng": [100, 50, 70]})
    prof = {"lines": {"table": "HD", "order_id": "Mã", "product": None, "qty": None, "amount": "Tiền hàng"},
            "date": {"table": "HD", "column": "Ngày"},
            "status": {"table": "HD", "column": "TT", "cancelled": ["huy"], "returned": [], "shipping": [], "completed": ["ok"]}}
    s = Sales({"HD": hd}, prof, AS_OF)
    assert s.revenue(*MARCH) == 170 and s.order_count(*MARCH) == 2 and s.best_sellers(*MARCH) == []


def test_blank_order_id_on_continuation_lines_belongs_to_the_order_above():
    so = pd.DataFrame({"Mã": ["A", None, "B", None], "Ngày": pd.to_datetime(["2025-03-01", None, "2025-03-02", None]),
                       "Hàng": ["x", "y", "x", "y"], "SL": [1, 1, 1, 1], "Tiền": [10, 5, 10, 5],
                       "_source": ["f|T03"] * 4})
    prof = {"lines": {"table": "So", "order_id": "Mã", "product": "Hàng", "qty": "SL", "amount": "Tiền"},
            "date": {"table": "So", "column": "Ngày"}}
    s = Sales({"So": so}, prof, AS_OF)
    assert s.revenue(*MARCH) == 30 and s.order_count(*MARCH) == 2  # identical 'y' lines are in different orders


def test_best_sellers_merge_spellings_of_one_product():
    so = pd.DataFrame({"Mã": ["A", "B", "C", "D"], "Ngày": pd.to_datetime(["2025-03-01"] * 4),
                       "Hàng": ["Pepsi 330ml", "PEPSI 330 ml", "Coca", "Pepsi 330ml"], "SL": [1, 2, 3, 1], "Tiền": [1] * 4})
    prof = {"lines": {"table": "So", "order_id": "Mã", "product": "Hàng", "qty": "SL", "amount": "Tiền"},
            "date": {"table": "So", "column": "Ngày"}}
    assert Sales({"So": so}, prof, AS_OF).best_sellers(*MARCH, k=2) == ["Pepsi 330ml", "Coca"]


def test_total_rows_without_order_id_are_not_orders():
    hd = pd.DataFrame({"Mã": ["A", "B", None], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-01", None]),
                       "Tiền": [100, 50, 150], "Ghi": [None, None, "Cộng ngày 01/03/2025"]})
    prof = {"lines": {"table": "HD", "order_id": "Mã", "product": None, "qty": None, "amount": "Tiền"},
            "date": {"table": "HD", "column": "Ngày"}}
    assert Sales({"HD": hd}, prof, AS_OF).revenue(*MARCH) == 150


def test_orders_lists_every_order_in_period_with_status_and_total(s):
    o = s.orders(*MARCH).set_index("order")
    assert list(o.index) == ["O1", "O2", "O3", "O4", "O5"]
    assert o.loc["O3", "status"] == "cancelled" and o.loc["O4", "status"] == "returned"  # negative line -> returned
    assert o.loc["O1", "amount"] == 80000 and o.loc["O5", "walk_in"] and not o.loc["O1", "walk_in"]


def test_null_walk_in_list_in_profile():
    prof = {**PROFILE, "customer": {"table": "So", "name": "Khách", "walk_in": None}}
    assert Sales(tables(), prof, AS_OF).revenue(*MARCH) == 195000


def test_period_arguments_in_every_shape_the_model_writes(s):
    assert s.revenue(MARCH) == s.revenue(*MARCH) == s.revenue("2025-03-01", pd.Timestamp("2025-03-31")) == 195000
    assert s.revenue(date(2025, 3, 2)) == 25000  # one day
    assert s.qty(MARCH, product="Bánh") == 6 and s.best_sellers(MARCH, k=1) == ["Bánh"]
    assert s.revenue_by("customer", MARCH) == {"An": 80000, "Bình": 25000}


def test_valid_filters_one_product_and_joins_a_catalog_by_name():
    t = tables()
    t["DM"] = pd.DataFrame({"Mã SKU": ["X1", "X2", "X3"], "Tên": ["CÀ PHÊ", "Trà  đào", "Bánh"],
                            "Nhóm": ["uống", "uống", "ăn"]})
    s = Sales(t, PROFILE, AS_OF)
    assert s.valid(*MARCH, product="cà-phê")["amount"].sum() == 75000
    v = s.valid(*MARCH, catalog="DM")  # no product code in the profile: joined on the name, spelling-insensitive
    assert v.groupby("Nhóm")["amount"].sum().to_dict() == {"uống": 105000, "ăn": 90000}
    assert v["customer"].isna().sum() == 1  # the walk-in line has no customer


def test_catalog_that_matches_nothing_raises_a_readable_error():
    t = tables(); t["DM"] = pd.DataFrame({"Mã": ["Z9"], "Nhóm": ["x"]})
    with pytest.raises(ValueError, match="không nối được"):
        Sales(t, PROFILE, AS_OF).valid(*MARCH, catalog="DM")


def test_period_passed_twice_as_tuples(s):
    assert s.revenue(MARCH, MARCH) == 195000 and len(s.orders(MARCH, MARCH)) == 5
    assert s.valid(MARCH, MARCH, product="Bánh")["amount"].sum() == 90000


def test_lines_with_product_codes_get_names_from_the_product_table():
    ct = pd.DataFrame({"Số": ["A", "B"], "Ngày": pd.to_datetime(["2025-03-01"] * 2), "Mã": ["SP01", "SP02"],
                       "SL": [3, 1], "Tiền": [30, 10]})
    sp = pd.DataFrame({"MaHH": ["SP01", "SP02"], "Tên gọi": ["Gỏi ngó sen tôm thịt", "Trà đá"], "ĐVT": ["dĩa", "ly"]})
    prof = {"lines": {"table": "CT", "order_id": "Số", "product": "Mã", "qty": "SL", "amount": "Tiền"},
            "date": {"table": "CT", "column": "Ngày"}}
    s = Sales({"CT": ct, "SP": sp}, prof, AS_OF)
    assert s.best_sellers(*MARCH, k=1) == ["Gỏi ngó sen tôm thịt"] and s.qty(*MARCH, product="gỏi ngó sen tôm thịt") == 3
    assert s.qty(*MARCH, product="SP02") == 1


def test_catalog_join_through_a_bridge_table():
    t = tables()
    t["SP"] = pd.DataFrame({"Tên SP": ["Cà phê", "Trà đào", "Bánh"], "SKU": ["X1", "X2", "X3"]})
    t["Thuoc"] = pd.DataFrame({"SKU": ["X2", "X3", "X9"], "Kê đơn": [False, True, True]})
    v = Sales(t, PROFILE, AS_OF).valid(*MARCH, catalog="Thuoc")  # lines carry names, the drug list only SKUs
    assert v.loc[v["Kê đơn"].fillna(False).astype(bool), "amount"].sum() == 90000


def test_base_units_from_lines_sold_in_the_base_unit(s):
    assert s.base_units() == {"Cà phê": "ly", "Trà đào": "ly"}  # Bánh only sold by the box: unknown


def test_created_hour_drives_shifts():
    so = pd.DataFrame({"Mã": ["A", "B"], "Ngày": pd.to_datetime(["2025-03-01"] * 2),
                       "Giờ": pd.to_datetime(["2025-03-01 09:15", "2025-03-01 15:40"]), "Tiền": [10, 30]})
    prof = {"lines": {"table": "So", "order_id": "Mã", "product": None, "qty": None, "amount": "Tiền"},
            "date": {"table": "So", "column": "Ngày"}}
    assert Sales({"So": so}, prof, AS_OF).df["hour"].tolist() == [9, 15]


def test_unit_conversion_written_as_text_and_blank_units_on_non_goods_lines():
    so = pd.DataFrame({"HĐ": ["A", "A", "A", "B"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-01", None, "2025-03-02"]),
                       "Tên hàng": ["Tã M", "Tã M", "Phí ship", "Sữa"], "SL": [1, 2, None, 3],
                       "ĐVT": ["thùng", "bịch", None, "lon"], "TT": [400, 200, 20, 300]})
    dm = pd.DataFrame({"Tên hàng": ["Tã M", "Sữa"], "ĐVT": ["bịch", "lon"], "Quy đổi": ["1 thùng = 4 bịch", None]})
    prof = {"lines": {"table": "BH", "order_id": "HĐ", "product": "Tên hàng", "qty": "SL", "unit": "ĐVT", "amount": "TT"},
            "date": {"table": "BH", "column": "Ngày"},
            "units": {"table": "DM", "product": "Tên hàng", "unit": "ĐVT", "factor": "Quy đổi"}}
    s = Sales({"BH": so, "DM": dm}, prof, AS_OF)
    assert s.df["base_qty"].tolist() == [4, 2, 3]  # the 'Phí ship' line (no quantity) is no goods


def test_named_lines_without_quantity_are_not_goods():
    so = pd.DataFrame({"HĐ": ["A", "A", "A", "B", "C"], "Ngày": pd.to_datetime(["2025-03-01", None, None, "2025-03-02",
                                                                                "2025-03-03"]),
                       "Tên hàng": ["Tã M", "Voucher", "Phí ship", "Sữa", "Sữa"], "SL": [1, None, None, 2, 1],
                       "TT": [400, -20, 25, 300, 150]})
    prof = {"lines": {"table": "BH", "order_id": "HĐ", "product": "Tên hàng", "qty": "SL", "amount": "TT"},
            "date": {"table": "BH", "column": "Ngày"}}
    s = Sales({"BH": so}, prof, AS_OF)
    assert s.revenue(*MARCH) == 850 and s.best_sellers(*MARCH, k=5) == ["Sữa", "Tã M"]


def test_base_units_from_the_catalog_when_lines_have_no_unit():
    so = pd.DataFrame({"HĐ": ["A", "B"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-02"]), "Mã": ["SP1", "SP2"],
                       "Tên": ["Siro ho", "Kem bôi"], "SL": [2, 1], "TT": [100, 50]})
    sp = pd.DataFrame({"Mã hàng": ["SP1", "SP2", "SP3"], "Đơn vị cơ bản": ["chai", "tuýp", "hộp"]})
    prof = {"lines": {"table": "BH", "order_id": "HĐ", "product": "Tên", "product_code": "Mã", "qty": "SL", "amount": "TT"},
            "date": {"table": "BH", "column": "Ngày"}}
    assert Sales({"BH": so, "SP": sp}, prof, AS_OF).base_units() == {"Siro ho": "chai", "Kem bôi": "tuýp"}


def test_walk_in_values_dropped_even_when_profile_forgets_them():
    t = tables()
    t["So"].loc[t["So"]["Khách"] == "Bình", "Khách"] = "kl"
    s = Sales(t, {**PROFILE, "customer": {"table": "So", "name": "Khách", "walk_in": []}}, AS_OF)
    assert "kl" not in set(s.df["customer"].dropna())


def test_column_given_product_and_code_roles_still_gets_catalog_names():
    so = pd.DataFrame({"Mã đơn": ["O1", "O2", "O3"], "Ngày": pd.to_datetime(["2025-03-01"] * 3),
                       "MaHang": ["SP01", "SP02", "SP01"], "SL": [1, 2, 3], "Tiền": [10, 20, 30]})
    cat = pd.DataFrame({"MaHang": ["SP01", "SP02"], "TenHang": ["Cà phê", "Trà đào"]})
    p = {"lines": {"table": "So", "order_id": "Mã đơn", "product": "MaHang", "product_code": "MaHang", "qty": "SL",
                   "amount": "Tiền"}, "date": {"table": "So", "column": "Ngày"}}
    s = Sales({"So": so, "Cat": cat}, p, AS_OF)
    assert set(s.df["product"]) == {"Cà phê", "Trà đào"} and set(s.df["code"]) == {"SP01", "SP02"}
