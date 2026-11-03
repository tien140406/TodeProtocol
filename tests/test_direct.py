from datetime import date

import pytest

from datamate.direct import route
from datamate.sales import Sales
from tests.test_sales import AS_OF, PROFILE, tables


@pytest.fixture
def s():
    return Sales(tables(), PROFILE, AS_OF)


@pytest.mark.parametrize("q,exp", [
    ("Tháng 3/2025 cửa hàng bán được tổng cộng bao nhiêu tiền?", {"type": "number", "answer": 195000}),
    ("dthu thang 3/2025 bnhiu", {"type": "number", "answer": 195000}),
    ("thang 3/2025 co bao nhieu don hang", {"type": "number", "answer": 3}),
    ("trung bình mỗi đơn tháng 3/2025 mang về bao nhiêu doanh thu", {"type": "number", "answer": 65000}),
    ("doanh thu tháng 3/2025 thay đổi bao nhiêu % so với tháng liền trước", {"type": "percent", "answer": 62.5}),
    ("tỉ lệ huỷ đơn tháng 3/2025 là bao nhiêu %", {"type": "percent", "answer": 20.0}),
    ("tháng 3/2025 ngày nào cửa hàng bán được nhiều tiền nhất", {"type": "date", "answer": "2025-03-03"}),
    ("mặt hàng bán chạy nhất tháng 3/2025 là gì", {"type": "string", "answer": "Bánh"}),
    ("top 2 sp bán nhiều nhất tháng 3/2025", {"type": "list", "answer": ["Bánh", "Cà phê"]}),
])
def test_route_core_intents(s, q, exp):
    assert route(q, AS_OF, s) == exp


@pytest.mark.parametrize("q", [
    "doanh thu tháng 3/2025 của khách An là bao nhiêu",          # customer filter: not handled here
    "doanh thu các đơn trả bằng tiền mặt tháng 3/2025",           # payment filter
    "doanh thu ca sáng tháng 3/2025",                              # shift filter
    "đến hết ngày 31/03/2025 khách còn nợ bao nhiêu",              # debt: other intent
    "doanh thu tháng 2/2025 và tháng 3/2025 lần lượt là bao nhiêu",  # two periods, list answer
])
def test_route_declines_what_it_cannot_answer_exactly(s, q):
    assert route(q, AS_OF, s) is None
