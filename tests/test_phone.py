from datetime import date

import pandas as pd

from datamate.phone import Phone, brand, model_line


def test_model_line_cuts_the_capacity_only():
    assert model_line("iPhone 16 Pro Max 256GB Titan Đen") == "iPhone 16 Pro Max"
    assert model_line("iPhone 14 Pro 128GB cũ 98%") == "iPhone 14 Pro"
    assert model_line("Nokia 105 4G") == "Nokia 105 4G"  # 4G is the network, not a capacity


def test_brand_is_the_first_word_iphone_is_apple():
    assert brand("iPhone 15 128GB Xanh") == "Apple"
    assert brand("Samsung Galaxy A56 5G 128GB Đen") == "Samsung"
    assert brand("realme C75 128GB") == "realme"


def _plan():
    ph = Phone.__new__(Phone)
    ph.plan = pd.DataFrame({"buy": [date(2025, 7, 3)], "price": [1000.0], "down": [400.0], "n": [3], "per": [200.0],
                            "due": [31]}, index=["33"])
    ph.paid = pd.DataFrame({"order": ["33", "33"], "day": [date(2025, 8, 30), date(2025, 10, 5)], "amount": [200.0, 200.0]})
    ph._cancelled = lambda: set()
    return ph


def test_due_dates_clip_to_month_end():
    assert _plan().due_dates("33") == [date(2025, 8, 31), date(2025, 9, 30), date(2025, 10, 31)]


def test_overdue_counts_periods_due_before_the_day_only():
    ph = _plan()
    assert ph.overdue(date(2025, 9, 30)).empty  # the period due today is not late yet
    assert ph.overdue(date(2025, 10, 1)).to_dict() == {"33": 200.0}
    assert ph.overdue(date(2025, 10, 5)).empty  # paid back on the 5th
