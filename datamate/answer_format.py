"""Coerce a candidate's (type, value) into the exact submission format (rulebook §9). None = invalid."""
import math
import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from datamate.cleaners import parse_date, parse_number

MONEY_MIN = 1000  # shortcut: |x| >= 1000 with decimals is treated as money and rounded to đồng; upgrade if a non-money metric that large shows up
MAX_PERCENT = 10000
_ISO = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")
_TRUE = {"true", "có", "co", "yes", "đúng", "dung", "1"}
_FALSE = {"false", "không", "khong", "no", "sai", "0"}


def _round(x: float, places: int) -> float:
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def _num(v) -> float | int | None:
    if isinstance(v, (bool, np.bool_)) or v is None:
        return None
    if isinstance(v, str):
        v = parse_number(v)
        if v is None:
            return None
    if isinstance(v, np.generic):
        v = v.item()
    if not isinstance(v, (int, float)) or isinstance(v, bool) or math.isnan(v) or math.isinf(v):
        return None
    return v


def _number(v):
    v = _num(v)
    if v is None:
        return None
    if float(v).is_integer():
        return int(v)
    if abs(v) >= MONEY_MIN:
        return int(_round(v, 0))
    r = _round(v, 2)
    return int(r) if r.is_integer() else r


def _date(v):
    if isinstance(v, str) and _ISO.match(v.strip()):
        s = v.strip()
        y = int(s[:4])
    else:
        if isinstance(v, (pd.Timestamp, datetime)):
            v = v.date()
        d = v if isinstance(v, date) else parse_date(v)
        if d is None:
            return None
        s, y = d.isoformat(), d.year
    return s if 2000 <= y <= 2100 else None


def _cell(v):
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return _date(v)
    n = _number(v) if not isinstance(v, str) else None
    if n is not None:
        return n
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip()


def _as_list(v) -> list:
    if isinstance(v, (pd.Series, pd.Index, np.ndarray)):
        return list(v)
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def format_answer(type_: str, value) -> dict | None:
    if type_ == "unanswerable":
        return {"type": "unanswerable", "reason": "" if value is None else str(value)}
    if type_ == "number":
        v = _number(value)
    elif type_ == "percent":
        n = _num(value)
        v = None if n is None or abs(n) > MAX_PERCENT else _round(n, 2)
        v = int(v) if v is not None and v.is_integer() else v
    elif type_ == "date":
        v = _date(value)
    elif type_ == "boolean":
        if isinstance(value, (bool, np.bool_)):
            v = bool(value)
        elif isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            v = value.strip().lower() in _TRUE
        else:
            v = None
    elif type_ == "string":
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        v = value.strip() if isinstance(value, str) and value.strip() else None
    elif type_ == "list":
        items = [_cell(x) for x in _as_list(value)]
        v = items if items and all(x is not None for x in items) else None
    elif type_ == "table":
        if isinstance(value, pd.DataFrame):
            value = {"columns": list(value.columns), "rows": value.values.tolist()}
        if not (isinstance(value, dict) and isinstance(value.get("columns"), list) and isinstance(value.get("rows"), list)):
            return None
        rows = [[_cell(c) for c in _as_list(r)] for r in value["rows"]]
        v = {"columns": [str(c) for c in value["columns"]], "rows": rows} if rows else None
    else:
        return None
    return None if v is None else {"type": type_, "answer": v}


def relabel(type_: str, value, expected: str | None) -> str:
    """Fix the type label when the value already fits the expected type (e.g. string '2025-10' for a 'tháng nào' question)."""
    if not expected or type_ == expected or type_ == "unanswerable":
        return type_
    safe = {
        ("number", "percent"): lambda v: _num(v) is not None,
        ("string", "date"): lambda v: isinstance(v, str) and bool(_ISO.match(v.strip())),
        ("list", "string"): lambda v: isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], str),
        ("string", "list"): lambda v: isinstance(v, str),
    }.get((type_, expected))
    return expected if safe and safe(value) else type_
