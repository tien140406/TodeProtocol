import json

import pytest

from datamate.qtype import guess_type


@pytest.mark.parametrize("q,t", [
    ("Tháng 10/2025 cửa hàng bán được tổng cộng bao nhiêu tiền?", "number"),
    ("thang 3/2026 hang nuoc ep dua hau (l) thu ve bao nhieu tien ha", "number"),
    ("Tháng 7/2025 mặt hàng Otrivin 0,1% xịt mũi chai 10ml bán được tổng cộng bao nhiêu chai?", "number"),
    ("thang 10/2025 dthu thay doi bao nhieu % so vs thang lien trc z", "percent"),
    ("tháng 5/2025 ngày nào cửa hàng bán được nhìu tiền nhất", "date"),
    ("ngày naof trong tháng 6/2025 dthu cao nhaats", "date"),
    ("thang 6/2025 hang nao chay nhat", "string"),
    ("Tháng 6/2025 ai mua hàng nhiều tiền nhất?", "string"),
    ("Top 3 sp bán nhiều nhất tháng 3 năm 2026 là những gì?", "list"),
    ("Cuối ngày hôm nay Bánh croissant còn mấy hộp chẵn, mấy cái lẻ?", "list"),
    ("tháng này, dthu các đơn trả bằng cod và các đơn trả bằng tm mỗi loại bao nhiêu", "list"),
    ("tinh den het ngay 14/09/2026, 5 khach nao dang no nhiu nhat, moi nguoi con no bnhiu ha", "table"),
    ("Cho mình hỏi doanh thu 3 tháng 6/2026, 7/2026, 8/2026 có tăng liên tục không?", "boolean"),
    ("check giùm từ tháng 2/2025 đến tháng 4/2025, dthu tháng sau có luôn cao hơn tháng trc k hả", "boolean"),
    ("Đếm giúp tôi số mặt hàng bán chậm đến mức trong giai đoạn từ 06/05/2025 đến hết 12/05/2025 không bán được lần nào.", "number"),
])
def test_guess_type_examples(q, t):
    assert guess_type(q) == t


def test_guess_type_train_accuracy(train_split):
    qs = {json.loads(l)["id"]: json.loads(l)["question"] for l in open(train_split / "questions.jsonl", encoding="utf-8")}
    golds = [json.loads(l) for l in open(train_split / "answers.jsonl", encoding="utf-8")]
    golds = [g for g in golds if g["type"] != "unanswerable"]
    ok = sum(guess_type(qs[g["id"]]) == g["type"] for g in golds)
    assert ok / len(golds) >= 0.97


def test_month_questions():
    from datamate.qtype import asks_month
    assert asks_month("e trong 3 thang tu thang 9/2025 den thang 11/2025, thang nao co dthu cao nhat")
    assert asks_month("doanh thu tháng naof lớn nhất")
    assert not asks_month("tháng 5/2025 ngày nào cửa hàng bán được nhìu tiền nhất")
