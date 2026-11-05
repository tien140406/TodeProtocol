"""Parsers for the messy values seen in shop files: '53.500đ', '86k', '115,000.0000', '1 thg 7 2025', Excel serials."""
import math
import re
import unicodedata
from datetime import date, datetime, time, timedelta

_EXCEL_EPOCH = datetime(1899, 12, 30)
_SERIAL_RANGE = (20000, 80000)  # 1954..2119
_NUM_RE = re.compile(r"^([+-]?)\s*(\d[\d.,]*)\s*(.*)$")
_MULT = {"k": 1e3, "nghìn": 1e3, "nghin": 1e3, "ngàn": 1e3, "tr": 1e6, "triệu": 1e6, "trieu": 1e6, "củ": 1e6}
_CURRENCY = {"đ", "d", "vnd", "vnđ", "đồng", "dong"}
_DATE_RES = [
    (re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})"), "ymd"),
    (re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})"), "dmy"),
    (re.compile(r"^(\d{1,2})\s*thg\s*(\d{1,2}),?\s*(\d{4})"), "dmy"),
    (re.compile(r"^ngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*(?:năm\s*)?(\d{4})"), "dmy"),
]
_DM_RE = re.compile(r"^(\d{1,2})[/.-](\d{1,2})$")
_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s)).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(unicodedata.normalize("NFC", str(s))).lower()).strip()


def _num_body(body: str) -> float | None:
    if "," in body and "." in body:
        dec = max(body.rfind(","), body.rfind("."))
        body = re.sub(r"[.,]", "", body[:dec]) + "." + body[dec + 1:]
    else:
        sep = "," if "," in body else "." if "." in body else None
        if sep:
            parts = body.split(sep)
            if len(parts) > 2 or len(parts[1]) == 3:  # thousands separator
                if not all(len(p) == 3 for p in parts[1:]):
                    return None
                body = "".join(parts)
            else:
                body = parts[0] + "." + parts[1]
    try:
        return float(body)
    except ValueError:
        return None


def parse_number(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return None if isinstance(x, float) and math.isnan(x) else x
    m = _NUM_RE.match(str(x).strip().lower())
    if not m:
        return None
    sign, body, suffix = m.groups()
    v = _num_body(body.rstrip(".,"))
    if v is None:
        return None
    suffix = suffix.strip()
    m = re.fullmatch(r"(tr|triệu|trieu|củ|k)\s*(\d+)\s*(đ|d|vnd|vnđ)?", suffix)
    if m:  # '1tr440' = 1.440.000, '1tr5' = 1.500.000, '2k5' = 2.500: the digits are the fraction of the unit
        v = (v + int(m[2]) / 10 ** len(m[2])) * _MULT[m[1]]
    elif suffix in _MULT:
        b = body.rstrip(".,")
        if len(re.findall(r"[.,]", b)) == 1:  # '3,185tr' = 3.185.000: before a unit word one separator is decimal
            v = float(re.sub(r"[.,]", ".", b))
        v *= _MULT[suffix]
    elif suffix and suffix not in _CURRENCY and (not suffix[0].isalpha() or "=" in suffix):
        return None  # e.g. '2025-07-01', '12/05', '1 thùng = 6 bịch' (a conversion); '1 bao 25kg' stays 1
    v = -v if sign == "-" else v
    return int(v) if float(v).is_integer() else v


def _serial(x: float) -> datetime | None:
    return _EXCEL_EPOCH + timedelta(days=x) if _SERIAL_RANGE[0] <= x <= _SERIAL_RANGE[1] else None


def parse_date(x, default_year: int | None = None, allow_serial: bool = False) -> date | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if isinstance(x, (int, float)):
        dt = _serial(x) if allow_serial and not math.isnan(x) else None
        return dt.date() if dt else None
    s = str(x).strip().lower()
    if allow_serial and re.fullmatch(r"\d+(\.\d+)?", s):
        return parse_date(float(s), allow_serial=True)
    try:
        for rx, order in _DATE_RES:
            m = rx.match(s)
            if m:
                a, b, c = map(int, m.groups())
                return date(a, b, c) if order == "ymd" else date(c, b, a)
        m = _DM_RE.match(s)
        if m and default_year:
            return date(default_year, int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None
    return None


def parse_datetime(x, allow_serial: bool = False) -> datetime | None:
    if isinstance(x, datetime):
        return x
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return _serial(x) if allow_serial and not math.isnan(x) else None
    d = parse_date(x, allow_serial=allow_serial)
    if d is None:
        return None
    m = _TIME_RE.search(str(x)) if isinstance(x, str) else None
    t = time(int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else time()
    return datetime.combine(d, t)
