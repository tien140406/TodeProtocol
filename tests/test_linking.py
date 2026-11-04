from datetime import date

import pandas as pd

from datamate.linking import link_entities, normalize_question, telex_fold
from datamate.prompt import build_messages
from datamate.loader import Business, Table


def shop(tables: dict[str, pd.DataFrame], readme="", start=date(2025, 3, 1), end=date(2026, 7, 9)) -> Business:
    return Business("biz_x", readme, {k: Table(k, v.assign(_source="f"), list(v.columns)) for k, v in tables.items()}, end, start)


def test_normalize_question_abbreviations():
    q = normalize_question("toongr dthu hôm qua là bn")
    assert "doanh thu" in q and "bao nhiêu" in q
    q = normalize_question("SL sp bán đc tháng này so vs tháng trc z")
    assert "số lượng sản phẩm" in q and "được" in q and "với" in q and "trước" in q


def test_normalize_question_keeps_money_k():
    assert "50k" in normalize_question("món giá 50k")


def test_telex_fold():
    assert telex_fold("bữa qua toongr cộng bán dduwowcj bnhiu lon") == "bua qua tong cong ban duoc bnhiu lon"
    assert telex_fold("heets hoom nay") == "het hom nay"
    assert telex_fold("similac max 900g") == "similac max 900g"


def test_link_entities_unaccented_question():
    b = shop({"san_pham": pd.DataFrame({"ma": ["SP1", "SP2", "SP3"],
                                        "ten": ["Clarityne 10mg hộp 1 vỉ x 10 viên", "Hapacol 150 hộp 24 gói", "Panadol Extra hộp 12 viên"]})})
    hits = link_entities("gia ban mot vien clarityne 10mg hop 1 vi x 10 vien vao ngay 14/06/2026 la bao nhiu", b)
    assert hits[0].value == "Clarityne 10mg hộp 1 vỉ x 10 viên"
    assert hits[0].table == "san_pham" and hits[0].column == "ten"


def test_link_entities_ignores_generic_short_values():
    b = shop({"so": pd.DataFrame({"dvt": ["ly", "chai", "ly", "hộp"], "hang": ["Trà chanh (M)", "Latte (L)", "Bạc xỉu (M)", "Cà phê sữa (M)"]})})
    hits = link_entities("doanh thu trà chanh (m) tháng này bao nhiêu ly", b)
    assert [h.value for h in hits][:1] == ["Trà chanh (M)"]
    assert all(h.value != "ly" for h in hits)


import pytest
from datamate.linking import telex_decode


@pytest.mark.parametrize("raw,exp", [
    ("cuwar", "cửa"), ("cuar", "của"), ("laf", "là"), ("soos", "số"), ("ddown", "đơn"), ("nhieeu", "nhiêu"), ("bans", "bán"),
    ("naof", "nào"), ("nhaats", "nhất"), ("nawm", "năm"), ("maays", "mấy"), ("ngayf", "ngày"), ("nowj", "nợ"),
    ("nhaapj", "nhập"), ("huyr", "huỷ"), ("luwowtj", "lượt"), ("thuoocs", "thuốc"), ("dduwowcj", "được"),
    ("toongr", "tổng"), ("giamr", "giảm"), ("hown", "hơn"), ("vowis", "với"), ("mawtj", "mặt"), ("tawng", "tăng"),
    ("bieets", "biết"), ("cuoois", "cuối"), ("trowr", "trở"), ("khachs", "khách"), ("thoaij", "thoại")])
def test_telex_decode(raw, exp):
    assert telex_decode(raw) == exp


@pytest.mark.parametrize("raw", ["gas", "max", "plus", "doanh", "thu", "ban", "x", "s", "tiger", "pomina", "ml", "kg"])
def test_telex_decode_leaves_real_words(raw):
    assert telex_decode(raw) is None


@pytest.mark.parametrize("q,must", [
    ("dthu hôm qua cuar cửa hàng laf bn z", ["doanh thu hôm qua của cửa hàng là bao nhiêu"]),
    ("sp bán dc nhiều nhất tuần rồi là gì", ["sản phẩm bán được nhiều nhất tuần rồi"]),
    ("e bua qua cua hang ban duoc may don", ["hôm qua"]),
    ("dthu hqua", ["doanh thu hôm qua"]),
    ("doanh thu tang hay giam bao nhieu % so vs th truoc", ["so với tháng truoc"]),
    ("cho hoi thang 11/2025 nha thuoc ban hang k ke don dc bao nhieu tien", ["không ke don được"]),
    ("dthu hàng hok kê đơn là bn ta", ["không kê đơn là bao nhiêu"]),
    ("top 5 hàng bán chạy nhất là j", ["là gì"]),
    ("dthu cac don tra bang tm va ck", ["tiền mặt", "chuyển khoản"]),
    ("có total mấy mawtj hàng ế", ["tổng", "mặt hàng"]),
    ("từ tháng 9 qua tháng 10 r tháng 11", ["rồi tháng 11"]),
    ("tuần rồi dthu ca chiều chênh ca sangs nhiêu %", ["ca sáng", "bao nhiêu %"]),
])
def test_normalize_question_full(q, must):
    n = normalize_question(q)
    for m in must:
        assert m in n, (q, n)


def test_normalize_keeps_product_names():
    n = normalize_question("tháng 3 bán bao nhiêu bình gas Petrolimex 12kg, hộp 5 vỉ x 10 viên")
    assert "gas petrolimex 12kg" in n and "5 vỉ x 10 viên" in n
    assert "laf" in normalize_question("doanh thu Laf Coffee", keep={"laf"})


def test_unknown_words_flags_only_unexplained_tokens():
    from datamate.vnlang import unknown_words
    assert unknown_words("doanh thu xyzq hôm qua là bao nhiêu") == ["xyzq"]
    assert unknown_words("bán được bao nhiêu chai 500ml, hộp 5 vỉ x 10 viên, size m") == []
    assert unknown_words("doanh thu gas petrolimex tháng này", keep={"gas", "petrolimex"}) == []
    assert unknown_words("doanh thu gas petrolimex tháng này") == ["petrolimex"]  # 'gas' is a known English shop word
    assert unknown_words("cua hang ban duoc may don nguoi mua") == []  # unaccented Vietnamese is fine


def test_prompt_lists_unknown_words():
    b = shop({"So": pd.DataFrame({"Hàng": ["Trà đào", "Bạc xỉu", "Latte"]})})
    user = build_messages("dthu qwzx hqua", date(2026, 11, 1), b, "RB", [], [], [])[-1]["content"]
    assert "Từ chưa nhận ra" in user and "qwzx" in user


def test_unknown_words_ignore_codes_and_currency():
    from datamate.vnlang import unknown_words
    assert unknown_words("lên giá 105.000đ, nhân viên mã NV002 bán bao nhiêu") == []


import pytest as _pytest


@_pytest.mark.parametrize("raw,exp", [
    ("doanh thu th2/2026", "doanh thu tháng 2/2026"),
    ("dthu tháng 3/25 bao nhiêu", "tháng 3/2025"),
    ("đơn ngày 05/03/26", "05/03/2026"),
    ("doanh thu 03-2026", "03/2026"),
    ("ngày 2026-03-05", "05/03/2026"),
    ("t11/2025 bán được", "tháng 11/2025"),
])
def test_other_date_writings_become_standard(raw, exp):
    from datamate.vnlang import normalize_dates
    assert exp in normalize_dates(raw.lower())


def test_date_rewrites_leave_day_month_and_sizes_alone():
    from datamate.vnlang import normalize_dates
    assert normalize_dates("ngày 25/12 bán") == "ngày 25/12 bán"      # day/month without a year
    assert normalize_dates("hộp 2 vỉ x 12 viên") == "hộp 2 vỉ x 12 viên"
    assert normalize_dates("tháng 3/2025") == "tháng 3/2025"
    assert normalize_dates("thép d12 cây 11.7m") == "thép d12 cây 11.7m"


@_pytest.mark.parametrize("raw,exp", [
    ("mik mún bit dt tháng ni của wán", "mình muốn biết doanh thu tháng này của quán"),
    ("dh hqua bn", "đơn hàng hôm qua bao nhiêu"),
    ("kh nào mua nhìu nhut trog th3/2026", "khách nào mua nhiều nhất trong tháng 3/2026"),
    ("cho mik hỏi ncc nào nhập nhiều tiền nhất", "cho mình hỏi nhà cung cấp nào nhập nhiều tiền nhất"),
    ("lng tháng này bn", "lợi nhuận gộp tháng này bao nhiêu"),
    ("ln tháng trước được bao nhiêu", "lợi nhuận tháng trước được bao nhiêu"),
    ("gvhb quý 1 là bao nhiêu", "giá vốn hàng bán quý 1 là bao nhiêu"),
    ("cp nhập hàng tháng 3", "chi phí nhập hàng tháng 3"),
    ("đơn trên 2 củ", "đơn trên 2 triệu"), ("đơn trên 2củ trở lên", "đơn trên 2 triệu trở lên"),
    ("htk còn bao nhiêu", "hàng tồn kho còn bao nhiêu"),
])
def test_shop_abbreviations_and_teencode(raw, exp):
    assert normalize_question(raw) == exp


def test_ambiguous_abbreviations_need_context():
    assert normalize_question("kh") == "kh"                 # 'khách' or 'không': only expanded before a customer word
    assert normalize_question("dt 0901234567") == "dt 0901234567"  # 'điện thoại' here, not 'doanh thu'
    assert normalize_question("ni") == "ni"
    assert normalize_question("cp thép") == "cp thép"        # 'cổ phiếu' in a stock chat: only before a cost word
    assert normalize_question("ok ln") == "ok ln"
    assert "gp-129jxk" in normalize_question("máy bơm GP-129JXK")  # a product code, not 'gross profit'
    assert "htk-01" in normalize_question("bán bao nhiêu htk-01")            # 'luôn' in teencode: only before a profit word
    assert normalize_question("bán được 2 củ hành") == "bán được 2 củ hành"  # a count of bulbs, not 2 triệu
