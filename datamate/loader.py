"""Deterministic loader: every CSV/XLSX/SQLite file of a shop -> typed pandas tables + README."""
import csv
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path

import openpyxl
import pandas as pd

from datamate.cleaners import norm_key, parse_date, parse_number

HEADER_SCAN_ROWS = 20
TYPE_THRESHOLD = 0.9
ALL_VALUES_MAX = 30
MAX_LOAD_WORKERS = 8  # each openpyxl process can peak near 1 GB; 8 keeps a 16 GB dev laptop safe
_DATE_NAME = re.compile(r"ngay|date|gio|thoi gian|han dung|han su dung|time")
_KEEP_STR_NAME = re.compile(r"^ma\b|^ma[ _]|phone|sdt|dien thoai|vach|barcode|bien so|so lo|^so (phieu|ct|chung tu|hd)|imei|serial|so seri")
_FOOTER = re.compile(r"^(cong|tong|ghi chu)\b")
_STEM_SUFFIX = re.compile(r"(_T\d{1,2}_\d{4}|_Thang\d{1,2}_\d{4}|_\d+)$", re.I)
_YEAR = re.compile(r"(20\d{2})")
_DATA_END = re.compile(r"Dữ liệu có đến hết (\d{1,2}/\d{1,2}/\d{4})")
_TIME = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    raw_columns: list[str]
    descriptions: dict[str, str] = field(default_factory=dict)
    parse_fail: dict[str, float] = field(default_factory=dict)  # column -> share of non-empty cells lost when typing


@dataclass
class Business:
    business_id: str
    readme: str
    tables: dict[str, Table]
    data_end: date | None
    data_start: date | None


def _readme_columns(readme: str) -> dict[str, dict[str, str]]:
    """{file name: {column: description}} from '## Cột trong `f`' sections."""
    out, cur = {}, None
    for line in readme.splitlines():
        m = re.match(r"^##\s*Cột trong\s*`([^`]+)`", line)
        if m:
            cur = out.setdefault(m.group(1), {})
            continue
        if line.startswith("## "):
            cur = None
        m = re.match(r"^\s*-\s*\*\*(.+?)\*\*\s*:\s*(.*)$", line)
        if cur is not None and m:
            cur[m.group(1).strip()] = m.group(2).strip()
    return out


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and v != v)


def _find_header(rows: list[list], known: set[str]) -> int:
    best, best_score = 0, (-1, -1)
    for i, row in enumerate(rows[:HEADER_SCAN_ROWS]):
        cells = [c for c in row if isinstance(c, str) and c.strip()]
        score = (sum(norm_key(c) in known for c in cells), len(cells))
        if score > best_score:
            best, best_score = i, score
    return best


def _frame(rows: list[list], known: set[str]) -> pd.DataFrame | None:
    rows = [list(r) for r in rows if r is not None]
    if not rows:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [None] * (width - len(r)) for r in rows]
    h = _find_header(rows, known)
    cols, seen = [], {}
    for j, c in enumerate(rows[h]):
        name = str(c).strip() if not _empty(c) else f"col_{j}"
        seen[name] = seen.get(name, 0) + 1
        cols.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    header = [None if _empty(c) else str(c).strip() for c in rows[h]]
    body = []
    for r in rows[h + 1:]:
        vals = [None if _empty(v) else (v.strip() if isinstance(v, str) else v) for v in r]
        filled = [v for v in vals if v is not None]
        if not filled or vals == header:  # blank line or header repeated by the export
            continue
        if len(filled) <= 2 and isinstance(filled[0], str) and _FOOTER.match(norm_key(filled[0])):
            continue  # "Cộng ...", "Tổng ...", "Ghi chú: ..." footer lines
        body.append(vals)
    df = pd.DataFrame(body, columns=cols, dtype=object)
    empty_cols = [c for c in df.columns if c.startswith("col_") and df[c].isna().all()]
    return df.drop(columns=empty_cols)


def _to_datetime(v, year: int | None):
    if isinstance(v, datetime):
        return v
    d = parse_date(v, default_year=year, allow_serial=True)
    if d is None:
        return None
    if isinstance(v, float) and not v.is_integer():  # Excel serial with time fraction
        return pd.Timestamp(datetime(1899, 12, 30)) + pd.to_timedelta(v, unit="D")
    m = _TIME.search(v) if isinstance(v, str) else None
    t = time(int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else time()
    return datetime.combine(d, t)


def _as_text(v):
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


_TRUE_WORDS = {"true", "co", "yes"}
_BOOL_WORDS = _TRUE_WORDS | {"false", "khong", "no"}


def _coerce(df: pd.DataFrame, years: list[int | None], descriptions: dict[str, str]) -> tuple[pd.DataFrame, dict[str, float]]:
    df = df.copy()
    fails = {}
    for c in df.columns:
        if c.startswith("_"):
            continue
        s = df[c]
        mask = s.notna()
        n = int(mask.sum())
        if n == 0:
            continue
        key = norm_key(c)
        words = {norm_key(v) for v in s[mask].unique()}
        if words <= _BOOL_WORDS:  # TRUE/FALSE flags: as text, astype(bool) would make 'False' true
            df[c] = s.map(lambda v: norm_key(v) in _TRUE_WORDS if pd.notna(v) else None).astype("boolean")
            continue
        if _DATE_NAME.search(key) or _DATE_NAME.search(norm_key(descriptions.get(c, ""))[:20]):
            parsed = [_to_datetime(v, y) if m else None for v, y, m in zip(s, years, mask)]
            ok = sum(p is not None for p in parsed)
            if ok >= TYPE_THRESHOLD * n:
                fails[c] = 1 - ok / n
                df[c] = pd.to_datetime(pd.Series(parsed, index=df.index), errors="coerce")
                continue
        if _KEEP_STR_NAME.search(key) or any(isinstance(v, str) and re.match(r"^0\d", v) for v in s[mask]):
            df[c] = s.map(_as_text)
            continue
        nums = [parse_number(v) if m else None for v, m in zip(s, mask)]
        ok = sum(x is not None for x in nums)
        if ok >= TYPE_THRESHOLD * n:
            fails[c] = 1 - ok / n
            df[c] = pd.to_numeric(pd.Series(nums, index=df.index, dtype=object), errors="coerce")
        else:
            df[c] = s.map(lambda v: None if v is None else (v if isinstance(v, str) else str(v)))
    return df, fails


def _sheet_year(*names: str) -> int | None:
    for n in names:
        m = _YEAR.search(n)
        if m:
            return int(m.group(1))
    return None


def _raw_sheets(path: Path, known: set[str]):
    """Yield (sheet_name, raw DataFrame) for csv/xlsx files."""
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            yield "", _frame(list(csv.reader(f)), known)
    else:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for ws in wb.worksheets:
                yield ws.title, _frame(list(ws.iter_rows(values_only=True)), known)
        finally:
            wb.close()


def load_business(path: Path) -> Business:
    path = Path(path)
    readme_path = path / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    readme_cols = _readme_columns(readme)
    groups: dict[tuple, list] = {}  # (stem, columns) -> [(source, year, df)]
    tables: dict[str, Table] = {}
    for f in sorted(path.iterdir()):
        ext = f.suffix.lower()
        if ext in (".sqlite", ".db"):
            con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
            try:
                names = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
                for t in names:
                    raw = pd.read_sql_query(f'select * from "{t}"', con).astype(object)
                    raw = raw.where(raw.notna(), None)
                    df, fails = _coerce(raw, [None] * len(raw), {})
                    df["_source"] = f"{f.name}|{t}"
                    tables[t] = Table(t, df, list(raw.columns), {}, fails)
            finally:
                con.close()
            continue
        if ext not in (".csv", ".xlsx", ".xlsm"):
            continue
        desc = readme_cols.get(f.name, {})
        known = {norm_key(c) for c in desc}
        stem = _STEM_SUFFIX.sub("", f.stem)
        for sheet, df in _raw_sheets(f, known):
            if df is None or df.empty:
                continue
            key = (stem, tuple(df.columns))
            groups.setdefault(key, []).append((f"{f.name}|{sheet}" if sheet else f.name,
                                               _sheet_year(sheet, f.stem), df, desc))
    stems = {}
    for stem, _ in groups:
        stems[stem] = stems.get(stem, 0) + 1
    for (stem, cols), parts in groups.items():
        name = stem if stems[stem] == 1 else f"{stem}__{parts[0][0].split('|')[-1]}"
        raw = pd.concat([p[2].assign(_source=p[0]) for p in parts], ignore_index=True)
        years = [p[1] for p in parts for _ in range(len(p[2]))]
        desc = parts[0][3]
        df, fails = _coerce(raw, years, desc)
        tables[name] = Table(name, df, list(cols), desc, fails)
    m = _DATA_END.search(readme)
    data_end = datetime.strptime(m.group(1), "%d/%m/%Y").date() if m else None
    add_alias_columns(tables)
    return Business(path.name, readme, tables, data_end, _data_start(tables))


_HONORIFIC = re.compile(r"^(?:a|anh|chi|c|em|e|co|chu|bac|ong|ba|thay)\s*[.\s]\s*")
_ROSTER_NAME = re.compile(r"(ho ten|ho va ten|ten|ten nhan vien|ten tho|nhan vien|ten nv)")
_SHORT_NAME = re.compile(r"ghi tat|viet tat|ten tat|ky hieu")


def _text_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "_source" and not pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_datetime64_any_dtype(df[c])]


def add_alias_columns(tables: dict[str, Table]) -> None:
    """Books written in shorthand get the full form next to it, so filters on the names a question uses work:
    staff written by nickname with an honorific ('a Đạt', 'A.Đạt') -> '<col> (họ tên)' from a staff roster whose one
    full name ends with that word; items written as shorthand -> '<col> (<column>)' for every column of a shorthand
    table ('Ghi tắt' -> 'Tên hàng', 'Loại'). Added only when the mapping covers most rows (public run I: models
    filtering 'dat' for 'Đạt' answered 0)."""
    rosters, shorts = [], []
    for t in tables.values():
        cols = {norm_key(c): c for c in t.df.columns if c != "_source"}
        if len(t.df) <= 200:
            name = next((c for k, c in cols.items() if _ROSTER_NAME.fullmatch(k)), None)
            if name is not None:
                last = {}
                for full in t.df[name].dropna().astype(str).str.strip():
                    if len(full.split()) >= 2:
                        last.setdefault(norm_key(full).split()[-1], []).append(full)
                rosters.append((t.name, {k: v[0] for k, v in last.items() if len(v) == 1}))
        short = next((c for k, c in cols.items() if _SHORT_NAME.search(k)), None)
        if short is not None:
            m = t.df.dropna(subset=[short]).drop_duplicates(short)
            if m[short].astype(str).map(norm_key).is_unique:
                shorts.append((t.name, short, m))
    for t in tables.values():
        df = t.df
        for c in _text_cols(df):
            s = df[c].dropna().astype(str).str.strip()
            if s.empty:
                continue
            for rname, last in rosters:
                if rname == t.name or not last or s.nunique() > 60:
                    continue
                key = s.map(lambda v: norm_key(_HONORIFIC.sub("", norm_key(v))))
                full = key.map(lambda k: last.get(k) if len(k.split()) == 1 else None)
                if full.notna().mean() >= 0.8 and full.nunique() >= 2 and (key != s.map(norm_key)).any() | (full != s).any():
                    df[f"{c} (họ tên)"] = full.reindex(df.index)
                    break
            for sname, short, m in shorts:
                if sname == t.name:
                    continue
                keys = s.map(norm_key)
                # a book mixing shorthand and full names ('CL 9D', 'Kính cường lực 9D'): both find the row
                table = pd.concat([m.assign(_k=m[k].astype(str).map(norm_key)) for k in dict.fromkeys([short, *_text_cols(m)])]).drop_duplicates("_k").set_index("_k")
                if keys.isin(table.index).mean() < 0.8:
                    continue
                for col in m.columns:
                    if col in (short, "_source") or f"{c} ({col})" in df.columns:
                        continue
                    df[f"{c} ({col})"] = keys.map(table[col]).reindex(df.index)
                break


def _data_start(tables: dict[str, Table]) -> date | None:
    dated = [t for t in tables.values() if any(pd.api.types.is_datetime64_any_dtype(t.df[c]) for c in t.df.columns)]
    if not dated:
        return None
    t = max(dated, key=lambda t: len(t.df))
    mins = [t.df[c].min() for c in t.df.columns if pd.api.types.is_datetime64_any_dtype(t.df[c])]
    mins = [m for m in mins if pd.notna(m)]
    return min(mins).date() if mins else None


SMALL_TABLE = 12
_ORDER_ID = re.compile(r"^(ma |so |id )?(don|don hang|hoa don|hd|dh|bill|phieu|order)( id| so| ma)?$")


def order_level_columns(df: pd.DataFrame) -> list[str]:
    """Number columns holding one value per order on a line-level table (order total, shipping fee, paid, trade-in):
    the same on every line of each order with several lines, and not one value for the whole table."""
    oid = next((c for c in df.columns if _ORDER_ID.match(norm_key(str(c)).replace("_", " ").strip())), None)
    if oid is None:
        return []
    multi = df[df[oid].notna() & df.duplicated(oid, keep=False)]
    if multi[oid].nunique() < 30:
        return []
    out = []
    for c in df.columns:
        if c == oid or not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]) or df[c].nunique() < 3:
            continue
        if df[c].fillna(0).eq(0).mean() > 0.5:  # mostly zero (returned qty per lot line): the same within orders by chance
            continue
        if multi.groupby(oid)[c].nunique(dropna=False).eq(1).mean() >= 0.98:
            out.append(c)
    return out


def schema_summary(b: Business, n_rows: int = 3) -> str:
    out = []
    for t in b.tables.values():
        df = t.df
        out.append(f"### bảng `{t.name}` ({len(df)} dòng)")
        per_order = order_level_columns(df)
        for c in df.columns:
            if c == "_source":
                continue
            s = df[c].dropna()
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                info = f"datetime, {s.min()} .. {s.max()}" if len(s) else "datetime, rỗng"
            elif pd.api.types.is_numeric_dtype(df[c]):
                info = f"number, {s.min()} .. {s.max()}" if len(s) else "number, rỗng"
            else:
                vc = s.astype(str).value_counts()
                if len(vc) <= ALL_VALUES_MAX:  # statuses, payment methods...: a rare value missed = wrong filter
                    info = f"text, đủ {len(vc)} giá trị: {vc.index.tolist()}"
                else:
                    info = f"text, {len(vc)} giá trị khác nhau, vd: {vc.index[:5].tolist()}"
            if c in per_order:
                info += "; MỘT giá trị cho cả đơn, lặp ở mọi dòng của đơn: lấy một lần mỗi đơn, KHÔNG cộng theo dòng"
            d = t.descriptions.get(c)
            out.append(f"- `{c}`: {info}" + (f" — {d}" if d else ""))
        # a short table (unit factors, staff, price list) is shown whole: the model needs every row of it
        out.append(df.drop(columns="_source").head(len(df) if len(df) <= SMALL_TABLE else n_rows)
                   .to_string(index=False, max_colwidth=40))
        out.append("")
    return "\n".join(out)


def cache_path(path: Path, cache_dir: Path) -> Path:
    import hashlib

    sig = "|".join(f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in sorted(Path(path).iterdir()) if f.is_file())
    here = Path(__file__).parent  # a parser change must invalidate the cache too
    sig += "|" + "".join((here / m).read_text(encoding="utf-8") for m in ("loader.py", "cleaners.py"))
    return Path(cache_dir) / f"{Path(path).name}-{hashlib.sha1(sig.encode()).hexdigest()[:12]}.pkl"


def profile_path(pkl: Path) -> Path:
    """Where the shop's sales profile (datamate/profile.py) is cached: next to its pickle, same data signature."""
    return Path(pkl).parent / "profiles" / f"{Path(pkl).stem}.json"


def load_cached(path: Path, cache_dir: Path) -> Business:
    """load_business with a pickle cache keyed by file names, sizes and mtimes (data is read-only at inference)."""
    import pickle

    path, cache_dir = Path(path), Path(cache_dir)
    target = cache_path(path, cache_dir)
    if target.exists():
        with open(target, "rb") as f:
            return pickle.load(f)
    b = load_business(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(b, f)
    tmp.replace(target)  # atomic: a crash never leaves a half-written cache
    return b


def _load_one(args):
    path, cache_dir = args
    try:
        return path.name, load_cached(path, cache_dir)
    except Exception as e:  # one broken shop must not stop the others
        return path.name, e


def load_all(paths: list[Path], cache_dir: Path, workers: int | None = None) -> dict[str, "Business | Exception"]:
    """Load shops in parallel processes (openpyxl parsing is CPU-bound); failures come back as exceptions."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(Path(p), Path(cache_dir)) for p in paths]
    workers = workers or min(len(jobs), os.cpu_count() or 1, MAX_LOAD_WORKERS) or 1
    if workers == 1:
        return dict(map(_load_one, jobs))
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_load_one, jobs))
