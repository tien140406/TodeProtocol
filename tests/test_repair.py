from datetime import date

import pandas as pd

from datamate.direct import route
from datamate.sales import Sales

D = date(2026, 8, 31)


def shop():
    so = pd.DataFrame({"Ngày": pd.to_datetime(["2026-08-01", "2026-08-02", "2026-08-03", "2026-08-05", "2026-08-06"]),
                       "Xe": ["wave 59B6-219.16", "Vario 50F1-334.29", "wave 59B6-219.16", "sirius 59U4-405.62", "wave 59B6-219.16"],
                       "Làm gì": ["thay nhớt Shell, vá xe", "nhớt láp + bugi", "bdtq", "làm điện", "thay nhớt"],
                       "Thợ": ["A.Đức", "a Đức", "Phúc", "Đức", "Phúc"], "Tiền": [165000, 90000, 150000, 80000, 0],
                       "Ghi chú": [None, None, None, None, "bảo hành, phiếu 1/8"]})
    tho = pd.DataFrame({"Họ tên": ["Lương Chi Đức", "Đoàn Bảo Phúc"], "Hoa hồng (%)": [25, 28]})
    prof = {"lines": {"table": "So", "order_id": None, "product": None, "qty": None, "amount": "Tiền"},
            "date": {"table": "So", "column": "Ngày"}, "staff": {"table": "So", "name": "Thợ"}}
    return Sales({"So": so, "Tho": tho}, prof, D)


def test_repair_book_rules(monkeypatch):
    monkeypatch.setattr("datamate.direct.INDUSTRY_ROUTES", True)  # off in production, the library still works
    s = shop().at(D)
    ask = lambda q: route(q, D, s)["answer"]
    assert sorted(s.df["staff"].unique()) == ["Lương Chi Đức", "Đoàn Bảo Phúc"]  # 'A.Đức', 'a Đức', 'Đức' are one man
    assert ask("tháng 8/2026 tiệm có bao nhiêu lượt xe") == 5                 # warranty ticket included
    assert ask("tháng 8/2026 có bao nhiêu lượt thay nhớt") == 1               # not 'nhớt láp', not the warranty ticket
    assert ask("tháng 8/2026 có bao nhiêu lượt thay nhớt láp") == 1
    assert ask("tháng 8/2026 có bao nhiêu chiếc xe") == 3                     # plates
    assert ask("tháng 8/2026 trung bình mỗi phiếu thu bao nhiêu") == 121250   # 485000 / 4 paid tickets
    assert ask("tỉ lệ bảo hành tháng 8/2026 là bao nhiêu") == 25.0
    assert ask("tháng 8/2026 thợ nào làm nhiều lượt nhất") == "Lương Chi Đức"
    assert ask("tháng 8/2026 có bao nhiêu xe khách quen") == 1                 # wave: 2 paid tickets
    assert ask("tháng 8/2026 hoa hồng của thợ Đức là bao nhiêu") == 83750      # 335000 x 25%
