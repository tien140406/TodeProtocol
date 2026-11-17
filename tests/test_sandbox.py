import pickle
from datetime import date

import pandas as pd
import pytest

from datamate.loader import Business, Table
from datamate.sandbox import run_candidate

CAL = "date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday\n2025-01-22,3,23,12,2024,false,\n2025-02-07,5,10,1,2025,false,\n"


@pytest.fixture
def shop_pickle(tmp_path):
    df = pd.DataFrame({"Ngày": pd.to_datetime(["2025-03-01", "2025-03-02"]), "Tiền": [1000, 2500], "_source": "f"})
    b = Business("biz_x", "", {"SoBanHang": Table("SoBanHang", df, ["Ngày", "Tiền"])}, date(2025, 3, 31), date(2025, 3, 1))
    p = tmp_path / "b.pkl"
    p.write_bytes(pickle.dumps(b))
    cal = tmp_path / "calendar.csv"
    cal.write_text(CAL, encoding="utf-8")
    return p, cal


def test_correct_code_returns_value(shop_pickle):
    code = """
def answer(tables, periods, as_of):
    df = tables["SoBanHang"]
    s, e = periods.this_month(as_of)
    m = (df["Ngày"].dt.date >= s) & (df["Ngày"].dt.date <= e)
    return {"type": "number", "value": df.loc[m, "Tiền"].sum()}
"""
    r = run_candidate(code, *shop_pickle, date(2025, 3, 31))
    assert r.ok and r.type == "number" and r.value == 3500


def test_tet_is_bound_to_calendar(shop_pickle):
    code = "def answer(tables, periods, as_of):\n    return {'type': 'date', 'value': str(periods.tet(2025)[0])}\n"
    r = run_candidate(code, *shop_pickle, date(2025, 3, 31))
    assert r.ok and r.value == "2025-01-22"


def test_exception_returns_traceback(shop_pickle):
    r = run_candidate("def answer(tables, periods, as_of):\n    return tables['nope']\n", *shop_pickle, date(2025, 3, 31))
    assert not r.ok and "KeyError" in r.error


def test_timeout(shop_pickle):
    r = run_candidate("def answer(tables, periods, as_of):\n    while True: pass\n", *shop_pickle, date(2025, 3, 31), timeout=3)
    assert not r.ok and "timeout" in r.error and r.seconds < 10


def test_missing_answer_function(shop_pickle):
    r = run_candidate("x = 1\n", *shop_pickle, date(2025, 3, 31))
    assert not r.ok and "answer" in r.error


def test_dataframe_value_is_serialized(shop_pickle):
    code = "def answer(tables, periods, as_of):\n    return {'type': 'table', 'value': tables['SoBanHang'][['Tiền']]}\n"
    r = run_candidate(code, *shop_pickle, date(2025, 3, 31))
    assert r.ok and r.value == {"columns": ["Tiền"], "rows": [[1000], [2500]]}


def test_sql_helper_runs_duckdb_on_tables(shop_pickle):
    code = "def answer(tables, periods, as_of):\n    return {'type': 'number', 'value': sql('select sum(\"Tiền\") as s from \"SoBanHang\"')['s'][0]}\n"
    r = run_candidate(code, *shop_pickle, date(2025, 3, 31))
    assert r.ok and r.value == 3500


def test_source_column_hidden_from_candidate(shop_pickle):
    code = "def answer(tables, periods, as_of):\n    return {'type': 'list', 'value': list(tables['SoBanHang'].columns)}\n"
    assert run_candidate(code, *shop_pickle, date(2025, 3, 31)).value == ["Ngày", "Tiền"]


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="RLIMIT_AS only on POSIX (the Docker image)")
def test_memory_cap_turns_runaway_code_into_error(shop_pickle, monkeypatch):
    monkeypatch.setenv("DATAMATE_SANDBOX_MEM_MB", "1024")
    code = "def answer(tables, periods, as_of):\n    x = bytearray(4 * 1024**3)\n    return {'type': 'number', 'value': 1}\n"
    r = run_candidate(code, *shop_pickle, date(2025, 3, 31))
    assert not r.ok and "MemoryError" in r.error


def test_sales_library_available_when_profile_validated(shop_pickle, monkeypatch):
    import json
    from datamate.loader import profile_path
    monkeypatch.setenv("DATAMATE_ZYGOTE", "0")  # a fork worker keeps the shop it loaded; the profile changes below
    pkl, cal = shop_pickle
    code = "def answer(tables, periods, as_of):\n    return {'type': 'number', 'value': None if sales is None else sales.revenue(None, as_of)}\n"
    assert run_candidate(code, pkl, cal, date(2025, 3, 1)).value is None  # no profile yet: sales is None
    prof = {"lines": {"table": "SoBanHang", "order_id": None, "product": None, "qty": None, "amount": "Tiền"},
            "date": {"table": "SoBanHang", "column": "Ngày"}}
    profile_path(pkl).parent.mkdir(parents=True, exist_ok=True)
    profile_path(pkl).write_text(json.dumps({"profile": prof, "problems": ["x"]}), encoding="utf-8")
    assert run_candidate(code, pkl, cal, date(2025, 3, 1)).value is None  # profile with problems: not used
    profile_path(pkl).write_text(json.dumps({"profile": prof, "problems": []}), encoding="utf-8")
    assert run_candidate(code, pkl, cal, date(2025, 3, 1)).value == 1000  # bound to the question's as_of


def test_common_modules_need_no_import(shop_pickle):
    code = "def answer(tables, periods, as_of):\n    return {'type': 'number', 'value': int(pd.Series([1, 2]).sum() + np.int64(1))}\n"
    assert run_candidate(code, *shop_pickle, date(2025, 3, 31)).value == 4
