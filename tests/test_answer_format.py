import math
from datetime import date, datetime

import numpy as np
import pandas as pd

from datamate.answer_format import format_answer


def test_percent_rounds_half_up_two_decimals():
    assert format_answer("percent", -10.6899) == {"type": "percent", "answer": -10.69}
    assert format_answer("percent", 2.675) == {"type": "percent", "answer": 2.68}
    assert format_answer("percent", np.float64(12.4)) == {"type": "percent", "answer": 12.4}


def test_number_integral_and_money():
    assert format_answer("number", 4820000.0) == {"type": "number", "answer": 4820000}
    assert format_answer("number", np.int64(59)) == {"type": "number", "answer": 59}
    assert format_answer("number", 72709.5) == {"type": "number", "answer": 72710}  # money: round to đồng, half up
    assert format_answer("number", 18.6) == {"type": "number", "answer": 18.6}
    assert format_answer("number", 3.14159) == {"type": "number", "answer": 3.14}


def test_number_rejects_invalid():
    assert format_answer("number", float("nan")) is None
    assert format_answer("number", math.inf) is None
    assert format_answer("number", True) is None
    assert format_answer("number", None) is None


def test_list_always_list():
    assert format_answer("list", "Cà phê sữa") == {"type": "list", "answer": ["Cà phê sữa"]}
    assert format_answer("list", pd.Series([3.0, 10.0])) == {"type": "list", "answer": [3, 10]}
    assert format_answer("list", []) is None


def test_string():
    assert format_answer("string", "  Sting dâu 330ml ") == {"type": "string", "answer": "Sting dâu 330ml"}
    assert format_answer("string", ["Sting dâu 330ml"]) == {"type": "string", "answer": "Sting dâu 330ml"}
    assert format_answer("string", "") is None


def test_date():
    assert format_answer("date", pd.Timestamp("2025-05-10 13:00")) == {"type": "date", "answer": "2025-05-10"}
    assert format_answer("date", date(2025, 5, 10)) == {"type": "date", "answer": "2025-05-10"}
    assert format_answer("date", "2025-09") == {"type": "date", "answer": "2025-09"}
    assert format_answer("date", "10/05/2025") == {"type": "date", "answer": "2025-05-10"}
    assert format_answer("date", datetime(1900, 1, 1)) is None


def test_boolean():
    assert format_answer("boolean", np.bool_(True)) == {"type": "boolean", "answer": True}
    assert format_answer("boolean", "không") == {"type": "boolean", "answer": False}
    assert format_answer("boolean", 5) is None


def test_table_from_dataframe():
    df = pd.DataFrame({"khach_hang": ["Đỗ Đức An"], "so_tien_no": [404500.0]})
    assert format_answer("table", df) == {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["Đỗ Đức An", 404500]]}}
    assert format_answer("table", {"columns": ["a"], "rows": []}) is None


def test_unanswerable_and_unknown():
    assert format_answer("unanswerable", "shop không ghi địa chỉ") == {"type": "unanswerable", "reason": "shop không ghi địa chỉ"}
    assert format_answer("weird", 1) is None


def test_relabel_only_safe_conversions():
    from datamate.answer_format import relabel
    assert relabel("number", -0.85, "percent") == "percent"
    assert relabel("string", "2025-10", "date") == "date"
    assert relabel("list", ["Latte (M)"], "string") == "string"
    assert relabel("string", "Latte (M)", "list") == "list"
    assert relabel("number", 5, "list") == "number"
    assert relabel("string", "abc", "date") == "string"
    assert relabel("number", 5, None) == "number"
    assert relabel("unanswerable", "x", "number") == "unanswerable"
