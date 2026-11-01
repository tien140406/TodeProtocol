"""Time periods per rulebook §2. Every function returns an inclusive (start, end) pair of dates.

Generated answer() code calls these; relative periods never end after as_of.
"""
import calendar as _cal
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

Period = tuple[date, date]


def load_calendar(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date  # explicit: parse_dates leaves an empty column untyped
    df["lunar_leap"] = df["lunar_leap"].astype(str).str.lower().isin(["true", "1"])
    return df


def day(d: date) -> Period:
    return (d, d)


def yesterday(as_of: date) -> Period:
    return day(as_of - timedelta(days=1))


def last_n_days(as_of: date, n: int) -> Period:
    return (as_of - timedelta(days=n - 1), as_of)


def this_week(as_of: date) -> Period:
    return (as_of - timedelta(days=as_of.weekday()), as_of)


def last_week(as_of: date) -> Period:
    monday = as_of - timedelta(days=as_of.weekday())
    return (monday - timedelta(days=7), monday - timedelta(days=1))


def month(y: int, m: int) -> Period:
    return (date(y, m, 1), date(y, m, _cal.monthrange(y, m)[1]))


def this_month(as_of: date) -> Period:
    return (as_of.replace(day=1), as_of)


def prev_month_same_days(as_of: date) -> Period:
    """'Tháng trước' compared with 'tháng này': day 1 to the same day number, clamped to month end."""
    y, m = (as_of.year - 1, 12) if as_of.month == 1 else (as_of.year, as_of.month - 1)
    start, end = month(y, m)
    return (start, min(end, date(y, m, min(as_of.day, end.day))))


def month_no_year(m: int, as_of: date) -> int:
    """Year of 'tháng M' without a year: this year unless it starts after today."""
    return as_of.year if m <= as_of.month else as_of.year - 1


def quarter(y: int, q: int) -> Period:
    return (date(y, 3 * q - 2, 1), month(y, 3 * q)[1])


def quarter_no_year(q: int, as_of: date) -> int:
    return as_of.year if 3 * q - 2 <= as_of.month else as_of.year - 1


def ytd(as_of: date) -> Period:
    return (date(as_of.year, 1, 1), as_of)


def _lunar(cal: pd.DataFrame, d: int, m: int, y: int) -> date:
    hit = cal[(cal.lunar_day == d) & (cal.lunar_month == m) & (cal.lunar_year == y) & ~cal.lunar_leap]
    if hit.empty:
        raise ValueError(f"lunar {d}/{m}/{y} not in calendar")
    return hit["date"].iloc[0]


def tet(lunar_year: int, cal: pd.DataFrame) -> Period:
    """23 tháng Chạp (lunar year Y-1) to mùng 10 tháng Giêng (lunar year Y), inclusive."""
    return (_lunar(cal, 23, 12, lunar_year - 1), _lunar(cal, 10, 1, lunar_year))


def before_tet(lunar_year: int, cal: pd.DataFrame) -> Period:
    """Same number of days right before 23 tháng Chạp."""
    s, e = tet(lunar_year, cal)
    n = (e - s).days + 1
    return (s - timedelta(days=n), s - timedelta(days=1))


def shift_year(p: Period, years: int = 1) -> Period:
    def back(d: date) -> date:
        y = d.year - years
        return date(y, d.month, min(d.day, _cal.monthrange(y, d.month)[1]))
    return (back(p[0]), back(p[1]))


def clip_to_data(p: Period, data_start: date | None, data_end: date | None) -> Period | None:
    """Clip to the shop's data range; None when the period lies fully outside (rulebook §7: unanswerable)."""
    s = max(p[0], data_start) if data_start else p[0]
    e = min(p[1], data_end) if data_end else p[1]
    return (s, e) if s <= e else None
