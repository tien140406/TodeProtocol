"""Subprocess entry: python -I -m datamate._runner BUSINESS_PKL CALENDAR_CSV AS_OF  (candidate code on stdin).

Prints one JSON line: {"ok": true, "type": ..., "value": ...} or {"ok": false, "error": ...}.
"""
import contextlib
import functools
import inspect
import io
import json
import math
import os
import pickle
import sys
import tempfile
import traceback
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from datamate import periods

MAX_ERROR = 2000
DEFAULT_MEM_MB = 16384  # per sandbox; 4 run at once -> 64 GB of the 512 GB grading machine
pd.options.mode.copy_on_write = True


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


def limit_memory() -> int:
    """Cap this process's address space (POSIX) so runaway code raises MemoryError instead of exhausting the host."""
    mb = int(os.environ.get("DATAMATE_SANDBOX_MEM_MB", DEFAULT_MEM_MB))
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mb * 1024**2, mb * 1024**2))
    except (ImportError, ValueError, OSError):
        pass  # Windows dev machine: no RLIMIT; the timeout still applies
    return mb


def sql_helper(tables: dict, mem_mb: int | None = None):
    """sql('select ...') over the tables with DuckDB: memory-capped, spills big joins/sorts to disk."""
    con = None

    def sql(query: str) -> pd.DataFrame:
        nonlocal con
        if con is None:
            import duckdb
            limit = mem_mb or int(os.environ.get("DATAMATE_SANDBOX_MEM_MB", DEFAULT_MEM_MB))
            con = duckdb.connect(config={"memory_limit": f"{limit // 2}MB", "threads": 2,
                                         "temp_directory": os.path.join(tempfile.gettempdir(), "datamate_duck")})
            for name, df in tables.items():
                con.register(name, df)
        return con.execute(query).df()

    return sql


def load_sales(b, pkl: str):
    """The shop's Sales library when its cached profile validated (built by the pipeline before any question)."""
    from datamate.loader import profile_path
    from datamate.sales import Sales

    f = profile_path(pkl)
    if not f.exists():
        return None
    saved = json.loads(f.read_text(encoding="utf-8"))
    if saved.get("problems") or not saved.get("profile"):
        return None
    try:
        return Sales({k: t.df for k, t in b.tables.items()}, saved["profile"], date.today())
    except Exception:  # the pipeline already logged why; candidates just go without the library
        return None


def load_shop(pkl: str, cal_path: str) -> tuple[dict, SimpleNamespace, object]:
    with open(pkl, "rb") as f:
        b = pickle.load(f)
    tables = {k: t.df.drop(columns="_source") for k, t in b.tables.items()}  # copy-on-write: no duplicate data
    return tables, periods_api(periods.load_calendar(cal_path)), load_sales(b, pkl)


def execute(code: str, tables: dict, api: SimpleNamespace, as_of: date, sales=None) -> dict:
    """Run candidate code against loaded tables; never raises. Shared by the subprocess and the fork worker."""
    try:
        import datetime as dt
        import re

        ns = {"sql": sql_helper(tables), "sales": sales.at(as_of) if sales is not None else None,
              "pd": pd, "np": np, "re": re, "datetime": dt, "date": date, "timedelta": dt.timedelta}  # models forget imports
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns)
            if not callable(ns.get("answer")):
                raise NameError("code must define answer(tables, periods, as_of)")
            out = ns["answer"](tables, api, as_of)
        if not isinstance(out, dict) or "type" not in out:
            raise TypeError(f"answer() must return {{'type':..., 'value':...}}, got {type(out).__name__}")
        return {"ok": True, "type": str(out["type"]), "value": jsonable(out.get("value", out.get("reason")))}
    except Exception:
        return {"ok": False, "error": traceback.format_exc()[-MAX_ERROR:]}


def main() -> None:
    limit_memory()
    pkl, cal_path, as_of = sys.argv[1], sys.argv[2], date.fromisoformat(sys.argv[3])
    code = sys.stdin.buffer.read().decode("utf-8")  # -I ignores PYTHONIOENCODING; Windows default is cp1252
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        tables, api, sales = load_shop(pkl, cal_path)
        res = execute(code, tables, api, as_of, sales)
    except Exception:
        res = {"ok": False, "error": traceback.format_exc()[-MAX_ERROR:]}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
