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
