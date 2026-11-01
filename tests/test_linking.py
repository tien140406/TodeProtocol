from datetime import date

import pandas as pd

from datamate.linking import link_entities, normalize_question, telex_fold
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
