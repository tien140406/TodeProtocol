import json

import pandas as pd

from datamate.profile import build_profile, validate_profile
from tests.test_linking import shop


def biz():
    so = pd.DataFrame({"Mã đơn": ["O1", "O2"], "Ngày": pd.to_datetime(["2025-03-01", "2025-03-02"]),
                       "TT": ["xong", "hủy"], "Hàng": ["a", "b"], "SL": [1, 2], "Thành tiền": [10, 20]})
    return shop({"So": so})


GOOD = {"lines": {"table": "So", "order_id": "Mã đơn", "product": "Hàng", "qty": "SL", "amount": "Thành tiền"},
        "date": {"table": "So", "column": "Ngày"},
        "status": {"table": "So", "column": "TT", "cancelled": ["hủy"], "returned": [], "shipping": [], "completed": ["xong"]},
        "returns": {"negative_qty": True}}


def test_valid_profile_has_no_problems():
    assert validate_profile(GOOD, biz()) == []


def test_validator_catches_bad_columns_types_and_unmapped_statuses():
    bad = json.loads(json.dumps(GOOD))
    bad["lines"]["amount"] = "Tiền"                      # missing column
    bad["date"]["column"] = "Hàng"                       # not a date
    bad["status"]["cancelled"] = []                      # 'hủy' left unclassified
    probs = " | ".join(validate_profile(bad, biz()))
    assert "Tiền" in probs and "Hàng" in probs and "hủy" in probs


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, messages, seed, temperature, max_tokens=2048, thinking=False):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_build_profile_repairs_after_feedback():
    broken = json.loads(json.dumps(GOOD)); broken["status"]["cancelled"] = []
    llm = FakeLLM(["Đây là hồ sơ:\n```json\n" + json.dumps(broken, ensure_ascii=False) + "\n```",
                   "```json\n" + json.dumps(GOOD, ensure_ascii=False) + "\n```"])
    prof, probs = build_profile(biz(), llm)
    assert prof == GOOD and probs == [] and len(llm.calls) == 2
    assert "hủy" in llm.calls[1][-1]["content"]  # the validator's complaint is fed back


def test_build_profile_returns_none_when_no_json():
    prof, probs = build_profile(biz(), FakeLLM(["không biết", "không biết", "không biết"]))
    assert prof is None and probs


def two_table_biz():
    ct = pd.DataFrame({"Ma don": ["A", "A", "B"], "SP": ["x", "y", "x"], "SL": [1, 2, 1], "Tien": [10, 20, 10]})
    dh = pd.DataFrame({"Ma chung tu": ["A", "B"], "Ngay": pd.to_datetime(["2025-03-01", "2025-03-02"]), "TT": ["ok", "huy"]})
    return shop({"chi_tiet": ct, "don_hang": dh})


def test_normalize_hoists_nested_roles_and_infers_orders_join():
    from datamate.profile import normalize_profile
    raw = {"lines": {"table": "chi_tiet", "order_id": "Ma don", "product": "SP", "qty": "SL", "amount": "Tien",
                     "date": {"table": "don_hang", "column": "Ngay"},
                     "status": {"table": "don_hang", "column": "TT", "cancelled": ["huy"], "completed": ["ok"]}},
           "orders": None, "date": None, "status": None}
    p = normalize_profile(raw, two_table_biz())
    assert p["date"] == {"table": "don_hang", "column": "Ngay"}
    assert p["orders"] == {"table": "don_hang", "order_id": "Ma chung tu"}
    assert validate_profile(p, two_table_biz()) == []


def test_normalize_restores_table_prefix_and_drops_factorless_units():
    from datamate.profile import normalize_profile
    b = shop({"Bao__So": biz().tables["So"].df, "DM": pd.DataFrame({"Hàng": ["a"], "ĐVT": ["hộp"]})})
    raw = json.loads(json.dumps(GOOD))
    for r in ("lines", "date", "status"):
        raw[r]["table"] = "So"
    raw["lines"]["base_qty"] = "SL"
    raw["units"] = {"table": "DM", "product": "Hàng", "unit": "ĐVT", "factor": None}
    p = normalize_profile(raw, b)
    assert p["lines"]["table"] == "Bao__So" and p["units"] is None and validate_profile(p, b) == []


def test_feedback_names_the_table_that_has_a_misplaced_column_and_flags_missing_amount():
    b = shop({"So": biz().tables["So"].df, "Khac": pd.DataFrame({"x": [1]})})
    bad = json.loads(json.dumps(GOOD)); bad["date"]["table"] = "Khac"; bad["lines"]["amount"] = None
    probs = " | ".join(validate_profile(bad, b))
    assert "có ở bảng ['So']" in probs and "chưa chọn cột" in probs


def test_normalize_moves_order_role_to_the_orders_table_that_has_the_column():
    from datamate.profile import normalize_profile
    ct = pd.DataFrame({"Ma don": ["A", "A", "B"], "SP": ["x", "y", "x"], "SL": [1, 2, 1], "Tien": [10, 20, 10]})
    dh = pd.DataFrame({"Ma don": ["A", "B"], "Ngay": pd.to_datetime(["2025-03-01", "2025-03-02"])})
    quy = pd.DataFrame({"Ma don": ["A", "A", "B"], "Ngay": pd.to_datetime(["2025-03-01"] * 3)})  # payments: not unique
    b = shop({"ct": ct, "dh": dh, "quy": quy})
    raw = {"lines": {"table": "ct", "order_id": "Ma don", "product": "SP", "qty": "SL", "amount": "Tien"},
           "date": {"table": "ct", "column": "Ngay"}}
    p = normalize_profile(raw, b)
    assert p["date"]["table"] == "dh" and p["orders"] == {"table": "dh", "order_id": "Ma don"}
    assert validate_profile(p, b) == []


def test_validator_flags_a_forgotten_status_column():
    p = json.loads(json.dumps(GOOD)); p["status"] = None
    assert not any(m.startswith("status: null") for m in validate_profile(p, biz()))  # 'TT' is not a status name
    so = biz().tables["So"].df.rename(columns={"TT": "Trạng thái"})
    p["date"]["table"] = p["lines"]["table"] = "So"
    assert any(m.startswith("status: null") for m in validate_profile(p, shop({"So": so})))


def test_normalize_fills_order_amount_and_status_column_by_rulebook_names():
    from datamate.profile import normalize_profile
    hd = pd.DataFrame({"Mã bill": ["A", "B"], "Ngày": pd.to_datetime(["2025-03-01"] * 2), "Status": ["ok", "hủy"],
                       "Tien hang": [100, 50], "TongTien": [110, 55]})
    b = shop({"hd": hd})
    raw = {"lines": {"table": "hd", "order_id": "Mã bill", "product": None, "qty": None, "amount": None},
           "date": {"table": "hd", "column": "Ngày"}, "status": {"table": "hd", "column": "Ngày", "cancelled": ["hủy"]}}
    p = normalize_profile(raw, b)
    assert p["lines"]["amount"] == "Tien hang" and p["status"]["column"] == "Status"
    assert p["status"]["cancelled"] == ["hủy"]
    assert any("chưa xếp nhóm" in m and "ok" in m for m in validate_profile(p, b))  # left for the model to classify


def test_returns_table_listing_every_line_uses_its_returned_qty_column():
    from datamate.profile import normalize_profile
    from datamate.sales import Sales
    from datetime import date as _d
    so = pd.DataFrame({"Mã đơn": ["O1", "O2", "O3", "O4"], "Ngày": pd.to_datetime(["2025-03-01"] * 4),
                       "TT": ["xong", "hủy", "xong", "xong"], "Hàng": ["a"] * 4, "SL": [1] * 4, "Thành tiền": [10, 20, 30, 40]})
    lo = pd.DataFrame({"Mã đơn": ["O1", "O2", "O3", "O4"], "Số lượng trả (ĐVT cơ bản)": [0, 0, 0, 2]})
    b = shop({"So": so, "Lo": lo})
    raw = json.loads(json.dumps(GOOD)); raw["returns"] = {"negative_qty": False, "table": "Lo", "order_id": "Mã đơn"}
    p = normalize_profile(raw, b)
    assert p["returns"]["qty"] == "Số lượng trả (ĐVT cơ bản)" and validate_profile(p, b) == []
    s = Sales({k: t.df for k, t in b.tables.items()}, p, _d(2025, 3, 31))
    assert s.revenue(_d(2025, 3, 1), _d(2025, 3, 31)) == 40  # O2 cancelled, O4 returned
    p["returns"]["qty"] = None
    assert any(m.startswith("returns:") for m in validate_profile(p, b))  # 100% of orders 'returned': rejected


def test_normalize_fills_payment_column_by_name():
    from datamate.profile import normalize_profile
    so = biz().tables["So"].df.assign(**{"Trả bằng": ["cash", "transfer"]})
    p = normalize_profile(json.loads(json.dumps(GOOD)), shop({"So": so}))
    assert p["payment"] == {"table": "So", "column": "Trả bằng"}


def test_free_text_notes_as_status_only_need_status_like_notes_classified():
    from datamate.profile import normalize_profile
    hd = pd.DataFrame({"Ngày": pd.to_datetime(["2025-03-01"] * 4), "Tiền": [100, 0, 50, 70],
                       "Ghi chú": ["hẹn chiều lấy", "bảo hành, phiếu 7/7", "kiểm tra lại tuần sau", None]})
    b = shop({"So": hd})
    p = {"lines": {"table": "So", "order_id": None, "product": None, "qty": None, "amount": "Tiền"},
         "date": {"table": "So", "column": "Ngày"},
         "status": {"table": "So", "column": "Ghi chú", "cancelled": [], "returned": [], "shipping": [], "completed": []}}
    assert validate_profile(p, b) == []
    b2 = shop({"So": hd.assign(**{"Ghi chú": ["khách huỷ", None, None, None]})})
    assert any("khách huỷ" in m for m in validate_profile(p, b2))  # a cancellation hidden in notes must be classified


def test_order_level_goods_value_column_is_the_amount():
    from datamate.profile import normalize_profile
    hd = pd.DataFrame({"Mã hóa đơn": ["A"], "Ngày": pd.to_datetime(["2025-03-01"]), "TongTien": [110],
                       "Giá trị hàng": [100]})
    raw = {"lines": {"table": "hd", "order_id": "Mã hóa đơn", "product": None, "qty": None, "amount": None},
           "date": {"table": "hd", "column": "Ngày"}}
    assert normalize_profile(raw, shop({"hd": hd}))["lines"]["amount"] == "Giá trị hàng"


def big_biz():
    n = 10
    so = pd.DataFrame({"Mã đơn": [f"O{i}" for i in range(n)], "Ngày": pd.to_datetime(["2025-03-01"] * n),
                       "TT": ["hủy"] + ["xong"] * (n - 1), "Hàng": list("abcdeabcde"), "SL": [1] * n, "SL2": [2] * n,
                       "Thành tiền": [10] * n})
    return shop({"So": so})


class SeedReplies:
    """Greedy draft (temperature 0) answers `greedy`, sampled drafts answer `sampled`."""
    def __init__(self, greedy, sampled):
        self.greedy, self.sampled = greedy, sampled

    def complete(self, messages, seed, temperature, max_tokens=2048, think=False):
        p = self.greedy if temperature == 0 else self.sampled
        return "```json\n" + json.dumps(p, ensure_ascii=False) + "\n```"


def test_drafts_vote_for_the_commonest_usable_profile():
    from datetime import date
    from datamate.profile import draft_profiles
    other = json.loads(json.dumps(GOOD)); other["lines"]["qty"] = "SL2"
    prof, probs = draft_profiles(big_biz(), SeedReplies(GOOD, other), date(2025, 3, 31))
    assert probs == [] and prof["lines"]["qty"] == "SL2"  # 4 sampled drafts outvote the greedy one
    prof, _ = draft_profiles(big_biz(), SeedReplies(GOOD, GOOD), date(2025, 3, 31))
    assert prof["lines"]["qty"] == "SL"


def test_notes_column_becomes_status_when_the_model_leaves_it_out():
    from datamate.profile import normalize_profile
    so = pd.DataFrame({"STT": [1, 2, 3], "Ngày": pd.to_datetime(["2025-03-01"] * 3), "Hàng": ["a", "b", "c"],
                       "Thành tiền": [1, 2, 3], "Ghi chú": ["khách mang trả", "kiểm tra lại", None]})
    p = normalize_profile({"lines": {"table": "So", "order_id": "STT", "product": "Hàng", "amount": "Thành tiền"},
                           "date": {"table": "So", "column": "Ngày"}, "status": None}, shop({"So": so}))
    assert p["status"]["column"] == "Ghi chú" and p["status"]["returned"] == ["khách mang trả"]


def test_normalize_fills_a_forgotten_customer_column_by_name():
    from datamate.profile import normalize_profile
    so = pd.DataFrame({"Mã đơn": ["O1", "O2"], "Ngày": pd.to_datetime(["2025-03-01"] * 2), "Mã KH": ["KH1", "kl"],
                       "Thành tiền": [1, 2]})
    p = normalize_profile({"lines": {"table": "So", "order_id": "Mã đơn", "amount": "Thành tiền"},
                           "date": {"table": "So", "column": "Ngày"}}, shop({"So": so}))
    assert p["customer"] == {"table": "So", "name": "Mã KH", "walk_in": ["kl"]}


def test_normalize_finds_the_returns_table_by_its_returned_qty_column():
    from datamate.profile import normalize_profile
    so = pd.DataFrame({"Mã đơn": ["O1", "O2"], "Ngày": pd.to_datetime(["2025-03-01"] * 2), "Thành tiền": [1, 2]})
    lo = pd.DataFrame({"Mã đơn": ["O1", "O2"], "Số lượng": [1, 1], "Số lượng trả": [0, 1]})
    p = normalize_profile({"lines": {"table": "So", "order_id": "Mã đơn", "amount": "Thành tiền"},
                           "date": {"table": "So", "column": "Ngày"}, "returns": {"negative_qty": False, "table": None}},
                          shop({"So": so, "Lo": lo}))
    assert p["returns"] == {"negative_qty": False, "table": "Lo", "order_id": "Mã đơn", "qty": "Số lượng trả"}
