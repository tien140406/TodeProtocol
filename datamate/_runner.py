"""Subprocess entry: python -I -m datamate._runner BUSINESS_PKL CALENDAR_CSV AS_OF  (candidate code on stdin).

Prints one JSON line: {"ok": true, "type": ..., "value": ...} or {"ok": false, "error": ...}.
"""
import contextlib
import functools
import inspect
import io
import json
import math
import pickle
import sys
import traceback
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from datamate import periods

MAX_ERROR = 2000


def jsonable(v):
    if isinstance(v, pd.DataFrame):
        return {"columns": [str(c) for c in v.columns], "rows": [[jsonable(c) for c in r] for r in v.values.tolist()]}
    if isinstance(v, (pd.Series, pd.Index, np.ndarray, list, tuple)):
        return [jsonable(x) for x in list(v)]
    if isinstance(v, set):
        return sorted(jsonable(x) for x in v)
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return v.isoformat()[:10] if not isinstance(v, (pd.Timestamp, datetime)) or (v.hour, v.minute, v.second) == (0, 0, 0) else v.isoformat()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if v is pd.NaT or v is None or isinstance(v, (bool, int, float, str)):
        return None if v is pd.NaT else v
    return str(v)


def periods_api(cal: pd.DataFrame) -> SimpleNamespace:
    fns = {n: f for n, f in inspect.getmembers(periods, inspect.isfunction) if not n.startswith("_") and n != "load_calendar"}
    fns["tet"] = functools.partial(periods.tet, cal=cal)
    fns["before_tet"] = functools.partial(periods.before_tet, cal=cal)
    return SimpleNamespace(**fns)


def main() -> None:
    pkl, cal_path, as_of = sys.argv[1], sys.argv[2], date.fromisoformat(sys.argv[3])
    code = sys.stdin.buffer.read().decode("utf-8")  # -I ignores PYTHONIOENCODING; Windows default is cp1252
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        with open(pkl, "rb") as f:
            b = pickle.load(f)
        tables = {k: t.df.drop(columns="_source").copy() for k, t in b.tables.items()}
        api = periods_api(periods.load_calendar(cal_path))
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns)
            if not callable(ns.get("answer")):
                raise NameError("code must define answer(tables, periods, as_of)")
            out = ns["answer"](tables, api, as_of)
        if not isinstance(out, dict) or "type" not in out:
            raise TypeError(f"answer() must return {{'type':..., 'value':...}}, got {type(out).__name__}")
        res = {"ok": True, "type": str(out["type"]), "value": jsonable(out.get("value", out.get("reason")))}
    except Exception:
        res = {"ok": False, "error": traceback.format_exc()[-MAX_ERROR:]}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
