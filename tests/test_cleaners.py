from datetime import date, datetime

import pytest

from datamate.cleaners import norm_key, parse_date, parse_datetime, parse_number, strip_accents


@pytest.mark.parametrize("raw,exp", [
    ("53.500đ", 53500), ("-53.500đ", -53500), ("86k", 86000), ("1,2tr", 1200000),
    ("115,000.0000", 115000), ("275.513.100đ", 275513100), (120000, 120000),
    ("1 cây", 1), ("18.6", 18.6), ("", None), (None, None), ("abc", None),
    ("1.250.000 VND", 1250000), ("2 triệu", 2000000), ("1tr440", 1440000), ("3,185tr", 3185000), ("1.5k", 1500), ("1tr5", 1500000), ("2k5", 2500), (" 45,000 ", 45000), (3.5, 3.5),
    ("1 thùng = 6 bịch", None), ("2 m3", 2), ("1 bao 25kg", 1)])
def test_parse_number(raw, exp):
    assert parse_number(raw) == exp


def test_parse_number_rejects_bool_and_nan():
    assert parse_number(True) is None
    assert parse_number(float("nan")) is None


@pytest.mark.parametrize("raw,exp", [
    ("01/02/2025", date(2025, 2, 1)),
    (datetime(2026, 2, 1, 8, 47), date(2026, 2, 1)), ("1 thg 7 2025", date(2025, 7, 1)),
    ("2025-07-01", date(2025, 7, 1)), ("2025-07-01 08:30:00", date(2025, 7, 1)),
    ("1/7/2025", date(2025, 7, 1)), (date(2025, 7, 1), date(2025, 7, 1))])
def test_parse_date(raw, exp):
    assert parse_date(raw) == exp


def test_serial_only_when_allowed():
    assert parse_date(46054) is None
    assert parse_date(46054, allow_serial=True) == date(2026, 2, 1)
    assert parse_date("46054", allow_serial=True) == date(2026, 2, 1)


def test_parse_date_no_year():
    assert parse_date("05/03", default_year=2025) == date(2025, 3, 5)
    assert parse_date("05/03") is None


def test_parse_date_invalid():
    assert parse_date("31/02/2025") is None
    assert parse_date("hello") is None
    assert parse_date(None) is None


def test_parse_datetime():
    assert parse_datetime("01/02/2025 14:05") == datetime(2025, 2, 1, 14, 5)
    assert parse_datetime(datetime(2026, 2, 1, 8, 47, 28)) == datetime(2026, 2, 1, 8, 47, 28)


def test_norm_key():
    assert norm_key("  Nước Tinh  Khiết ") == "nuoc tinh khiet"
    assert norm_key("Đường") == "duong"
    assert strip_accents("Cà phê sữa") == "Ca phe sua"
