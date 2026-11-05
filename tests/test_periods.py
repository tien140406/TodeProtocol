from datetime import date

import pytest

from datamate import periods as P


@pytest.fixture
def train_calendar(train_split):
    return P.load_calendar(train_split / "calendar.csv")


def test_day_and_yesterday():
    assert P.day(date(2026, 3, 1)) == (date(2026, 3, 1), date(2026, 3, 1))
    assert P.yesterday(date(2026, 3, 1)) == (date(2026, 2, 28), date(2026, 2, 28))


def test_this_month():
    assert P.this_month(date(2026, 9, 20)) == (date(2026, 9, 1), date(2026, 9, 20))


def test_prev_month_same_days():
    assert P.prev_month_same_days(date(2026, 9, 20)) == (date(2026, 8, 1), date(2026, 8, 20))
    assert P.prev_month_same_days(date(2026, 3, 31)) == (date(2026, 2, 1), date(2026, 2, 28))
    assert P.prev_month_same_days(date(2026, 1, 15)) == (date(2025, 12, 1), date(2025, 12, 15))


def test_this_week_monday():
    assert P.this_week(date(2026, 11, 1)) == (date(2026, 10, 26), date(2026, 11, 1))  # 1/11/2026 là CN
    assert P.this_week(date(2026, 10, 26)) == (date(2026, 10, 26), date(2026, 10, 26))


def test_last_week():
    assert P.last_week(date(2026, 11, 1)) == (date(2026, 10, 19), date(2026, 10, 25))


def test_last_n_days():
    assert P.last_n_days(date(2025, 10, 25), 7) == (date(2025, 10, 19), date(2025, 10, 25))


def test_month():
    assert P.month(2024, 2) == (date(2024, 2, 1), date(2024, 2, 29))
    assert P.month(2025, 12) == (date(2025, 12, 1), date(2025, 12, 31))


def test_month_no_year():
    assert P.month_no_year(10, date(2026, 5, 16)) == 2025
    assert P.month_no_year(5, date(2026, 5, 16)) == 2026


def test_quarter():
    assert P.quarter(2026, 2) == (date(2026, 4, 1), date(2026, 6, 30))
    assert P.quarter_no_year(3, date(2026, 5, 16)) == 2025
    assert P.quarter_no_year(2, date(2026, 5, 16)) == 2026


def test_ytd():
    assert P.ytd(date(2026, 5, 16)) == (date(2026, 1, 1), date(2026, 5, 16))


def test_shift_year():
    assert P.shift_year((date(2024, 2, 1), date(2024, 2, 29))) == (date(2023, 2, 1), date(2023, 2, 28))


def test_relative_periods_never_pass_today():
    for as_of in [date(2026, 1, 1), date(2026, 3, 31), date(2026, 11, 1)]:
        for fn in (P.this_month, P.this_week, P.ytd, P.yesterday, P.last_week, P.prev_month_same_days):
            assert fn(as_of)[1] <= as_of


def test_tet_uses_calendar(train_calendar):
    assert P.tet(2025, train_calendar) == (date(2025, 1, 22), date(2025, 2, 7))  # đã đối chiếu calendar.csv train


def test_before_tet(train_calendar):
    assert P.before_tet(2025, train_calendar) == (date(2025, 1, 5), date(2025, 1, 21))  # 17 ngày ngay trước 23 Chạp


def test_clip_to_data():
    assert P.clip_to_data((date(2024, 1, 1), date(2024, 1, 31)), date(2025, 2, 1), date(2026, 4, 30)) is None
    assert P.clip_to_data((date(2025, 1, 15), date(2025, 2, 10)), date(2025, 2, 1), date(2026, 4, 30)) == (date(2025, 2, 1), date(2025, 2, 10))
    assert P.clip_to_data((date(2025, 3, 1), date(2025, 3, 31)), None, None) == (date(2025, 3, 1), date(2025, 3, 31))


def test_load_calendar_header_only(tmp_path):
    p = tmp_path / "calendar.csv"
    p.write_text("date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday\n", encoding="utf-8")
    assert len(P.load_calendar(p)) == 0
