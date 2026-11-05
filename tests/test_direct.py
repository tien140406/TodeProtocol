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
    ("dthu thang 3/2025 hon hay kem th truoc bnhiu %", {"type": "percent", "answer": 62.5}),
    ("tỉ lệ huỷ đơn tháng 3/2025 là bao nhiêu %", {"type": "percent", "answer": 20.0}),
    ("tháng 3/2025 cửa hàng có bao nhiêu % đơn bị huỷ", {"type": "percent", "answer": 20.0}),
    ("thang 3/2025 ti le don bi huy la bn phan tram", {"type": "percent", "answer": 20.0}),
    ("trong tháng 3/2025, cửa hàng có mấy đơn ở trạng thái huỷ", {"type": "number", "answer": 1}),
    ("đếm số đơn đã huỷ trong tháng 3/2025", {"type": "number", "answer": 1}),
    ("tháng 3/2025 ngày nào cửa hàng bán được nhiều tiền nhất", {"type": "date", "answer": "2025-03-03"}),
    ("mặt hàng bán chạy nhất tháng 3/2025 là gì", {"type": "string", "answer": "Bánh"}),
    ("top 2 sp bán nhiều nhất tháng 3/2025", {"type": "list", "answer": ["Bánh", "Cà phê"]}),
    ("doanh thu tháng 2/2025 và tháng 3/2025 lần lượt là bao nhiêu", {"type": "list", "answer": [120000, 195000]}),
    ("tháng nào doanh thu cao nhất trong 2 tháng 2/2025, 3/2025", {"type": "date", "answer": "2025-03"}),
    ("khách nào chi nhiều tiền nhất tháng 3/2025", {"type": "string", "answer": "An"}),
    ("tháng 3/2025 có bao nhiêu khách mua từ 1 đơn trở lên", {"type": "number", "answer": 2}),
    ("tháng 3/2025 có mấy đơn có doanh thu từ 50.000 đồng trở lên", {"type": "number", "answer": 2}),  # O1 80k, O5 90k
    ("tháng 3/2025 có mấy ngày đạt doanh thu từ 80.000 đồng trở lên", {"type": "number", "answer": 2}),
    ("tháng 3/2025 bán được bao nhiêu ly Cà phê", {"type": "number", "answer": 3}),
    ("dthu 2 tháng liền nhau kết thúc ở tháng 3/2025 là bao nhiêu mỗi tháng", {"type": "list", "answer": [120000, 195000]}),
])
def test_route_core_intents(s, q, exp):
    assert route(q, AS_OF, s) == exp


@pytest.mark.parametrize("q", [
    "doanh thu tháng 3/2025 của khách An là bao nhiêu",          # customer filter: not handled here
    "doanh thu các đơn trả bằng tiền mặt tháng 3/2025",           # payment filter
    "doanh thu ca sáng tháng 3/2025",                              # shift filter
    "tháng 3/2025 bán được bao nhiêu ly",  # Bánh's base unit is unknown (only sold by the box): it might be 'ly'
    "đến hết ngày 31/03/2025 khách còn nợ bao nhiêu",              # debt: other intent
])
def test_route_declines_what_it_cannot_answer_exactly(s, q):
    assert route(q, AS_OF, s) is None


@pytest.fixture
def shop_with_catalogs():
    import pandas as pd
    from tests.test_sales import tables
    t = tables()
    t["So"] = t["So"].assign(**{"TT toán": ["Tiền mặt", None, "Chuyển khoản", "Chuyển khoản", "Tiền mặt", "Tiền mặt",
                                           "Tiền mặt", "Thu hộ (COD)", "Tiền mặt", "Tiền mặt"]})
    t["SP"] = pd.DataFrame({"Tên hàng": ["Cà phê", "Trà đào", "Bánh"], "SKU": ["X1", "X2", "X3"],
                            "Nhóm hàng": ["đồ uống", "đồ uống", "bánh ngọt"]})
    t["Thuoc"] = pd.DataFrame({"SKU": ["X2", "X3", "X9"], "Hoạt chất": ["A", "B", "C"], "BanTheoDon": [0, 1, 1]})
    t["KH"] = pd.DataFrame({"Tên": ["An", "Bình", "Chi"], "Nhóm": ["thân thiết", "sỉ", "thân thiết"]})
    prof = {**PROFILE, "payment": {"table": "So", "column": "TT toán"}}
    return Sales(t, prof, AS_OF)


@pytest.mark.parametrize("q,exp", [
    ("doanh thu các đơn trả bằng tiền mặt tháng 3/2025", {"type": "number", "answer": 80000}),   # O1 (O5 is COD)
    ("dthu cac don tra bang ck thang 3/2025 chiem bao nhieu %", {"type": "percent", "answer": 12.82}),  # 25000/195000
    ("tháng 3/2025 doanh thu các đơn trả bằng tiền mặt và các đơn trả bằng chuyển khoản mỗi loại bao nhiêu",
     {"type": "list", "answer": [80000, 25000]}),
    ("tháng 3/2025 nhóm đồ uống bán được bao nhiêu tiền", {"type": "number", "answer": 105000}),
    ("doanh thu từ khách nhóm thân thiết tháng 3/2025", {"type": "number", "answer": 80000}),  # An; Chi's order returned
    ("tháng 3/2025 dthu hàng không kê đơn là bao nhiêu", {"type": "number", "answer": 105000}),
    ("thuốc có hoạt chất B tháng 3/2025 bán được bao nhiêu tiền", {"type": "number", "answer": 90000}),
    ("trung bình mỗi đơn của khách nhóm thân thiết tháng 3/2025 là bao nhiêu", {"type": "number", "answer": 80000}),
])
def test_route_filtered(shop_with_catalogs, q, exp):
    assert route(q, AS_OF, shop_with_catalogs) == exp


@pytest.mark.parametrize("q", [
    "doanh thu các đơn trả bằng ví điện tử tháng 3/2025",  # no shop value is an e-wallet
    "doanh thu nhóm hải sản tháng 3/2025",                 # no such group
    "doanh thu khách nhóm vip tháng 3/2025",
])
def test_route_filtered_declines_unknown_values(shop_with_catalogs, q):
    assert route(q, AS_OF, shop_with_catalogs) is None


def test_unit_price_and_price_rise_effect():
    import pandas as pd
    from datetime import date as _d
    so = pd.DataFrame({"Mã": ["A", "B", "C", "D"], "Ngày": pd.to_datetime(["2025-03-05", "2025-03-06", "2025-03-10", "2025-03-11"]),
                       "Hàng": ["Trà đào"] * 4, "SL": [2, 1, 1, 2], "ĐVT": ["ly"] * 4, "Đơn giá": [30000, 30000, 33000, 33000],
                       "Thành tiền": [60000, 30000, 33000, 66000]})
    prof = {"lines": {"table": "So", "order_id": "Mã", "product": "Hàng", "qty": "SL", "unit": "ĐVT", "amount": "Thành tiền"},
            "date": {"table": "So", "column": "Ngày"}}
    s = Sales({"So": so}, prof, AS_OF)
    assert route("ngày 10/03/2025 cửa hàng bán Trà đào với đơn giá bao nhiêu một ly", AS_OF, s) == \
        {"type": "number", "answer": 33000}
    q = "Trà đào lên giá 33.000đ từ ngày 09/03/2025; so 7 ngày kể từ ngày 09/03/2025 với 7 ngày ngay trước, số ly bán ra tăng hay giảm bao nhiêu %"
    assert route(q, AS_OF, s) == {"type": "percent", "answer": 0.0}  # 3 ly after vs 3 ly before


def test_product_names_fold_like_the_question():
    from datamate.direct import _fold, _text
    for name in ("Pin Panasonic AA", "Telfast HD 180mg hộp 3 vỉ x 10 viên", "Enterogermina 2 tỷ/5ml hộp 20 ống"):
        assert _fold(name) in _text(f"doanh thu {name} tháng 7/2025")  # telex ('AA'), abbreviations ('HD'), '/'
