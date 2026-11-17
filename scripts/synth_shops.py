"""Synthetic shops of business types absent from train (nail salon, appliance store selling on instalments,
laundry, gym), written the way small shops keep books (monthly sheets, title rows, nicknames with honorifics,
shorthand items, money as '270.000đ' / '270k', mixed date formats), with questions in casual Vietnamese and
answers computed by this script. The split feeds scripts/bank_from_train.py (few-shot examples for the code path).
Everything here is invented: no public/private test data is read.

usage: python scripts/synth_shops.py OUT_DIR [--seed 7] [--per-type 2] [--rulebook data/train/rulebook.md]
"""
import argparse
import calendar as cal
import hashlib
import json
import random
import shutil
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import openpyxl

LAST = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương", "Lý"]
MID = ["Văn", "Thị", "Minh", "Ngọc", "Thanh", "Quốc", "Bảo", "Gia", "Hữu", "Thu", "Kim", "Đức", "Mỹ", "Anh"]
FIRST = ["Hùng", "Lan", "Mai", "Tuấn", "Hà", "Linh", "Nam", "Trang", "Phong", "Vy", "Khoa", "Thảo", "Long", "Nhi",
         "Quân", "Yến", "Sơn", "Hạnh", "Tâm", "Duy", "Hiếu", "Trâm", "Lộc", "Châu", "Tín", "Uyên", "Kiên", "Oanh"]
HONOR = ["a {}", "A.{}", "{}", "c {}", "C.{}", "chị {}", "anh {}"]
ABBR = [("tháng", "th"), ("bao nhiêu", "bnhiu"), ("bao nhiêu", "bn"), ("được", "đc"), ("không", "ko"), ("doanh thu", "dthu"),
        ("khách hàng", "khách"), ("trung bình", "tb"), ("số lượng", "sl"), ("nhiêu", "nhiu"), ("với", "vs")]
TAIL = ["", "", "", " vậy?", " z?", " nha", " giúp mình", " ạ", " hen", " rứa?", " đó", " nhé shop"]


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


class Shop:
    """One synthetic business: books (list of sheets per file), README, questions with answers."""

    def __init__(self, bid: str, rng: random.Random, start: date, end: date):
        self.bid, self.rng, self.start, self.end = bid, rng, start, end
        self.files: dict[str, list[tuple[str, list[str], list[list]]]] = {}  # file -> [(sheet, header, rows)]
        self.readme: list[str] = []
        self.qa: list[tuple[str, date, dict]] = []

    # ---- messy writing ----
    def money(self, v: int):
        r = self.rng.random()
        if r < 0.45:
            return v
        if r < 0.75:
            return f"{v:,}".replace(",", ".") + "đ"
        if r < 0.9 and v % 1000 == 0:
            return f"{v // 1000}k"
        return f"{v:,}".replace(",", ".")

    def day(self, d: date):
        r = self.rng.random()
        if r < 0.5:
            return d.strftime("%d/%m/%Y")
        if r < 0.75:
            return f"{d.day} thg {d.month} {d.year}"
        return d.isoformat()

    def nick(self, full: str) -> str:
        return self.rng.choice(HONOR).format(full.split()[-1])

    def ask(self, text: str, as_of: date, answer: dict) -> None:
        q = text
        for a, b in ABBR:
            if a in q and self.rng.random() < 0.35:
                q = q.replace(a, b)
        if self.rng.random() < 0.25:
            q = strip_accents(q)
        if self.rng.random() < 0.3:
            q = q[0].lower() + q[1:]
        q = q.rstrip("?") + self.rng.choice(TAIL)
        self.qa.append((q, as_of, answer))

    def months(self) -> list[tuple[int, int]]:
        out, y, m = [], self.start.year, self.start.month
        while (y, m) <= (self.end.year, self.end.month):
            out.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out

    def month_sheets(self, fname: str, header: list[str], rows: list[tuple[date, list]], title: str) -> None:
        sheets = []
        for y, m in self.months():
            body = [r for d, r in rows if (d.year, d.month) == (y, m)]
            if body:
                sheets.append((f"T{m}-{y}", header, body, f"{title} tháng {m}/{y}"))
        self.files[fname] = sheets

    def write(self, root: Path) -> None:
        d = root / "data" / self.bid
        d.mkdir(parents=True, exist_ok=True)
        for fname, sheets in self.files.items():
            wb = openpyxl.Workbook()
            wb.remove(wb.active)
            for sheet in sheets:
                name, header, rows = sheet[:3]
                title = sheet[3] if len(sheet) > 3 else None
                ws = wb.create_sheet(name[:31])
                if title:  # a title row and a blank row above the header, as hand-made books have
                    ws.append([title])
                    ws.append([])
                ws.append(header)
                for r in rows:
                    ws.append(r)
            wb.save(d / fname)
        (d / "README.md").write_text("\n".join(self.readme) + "\n", encoding="utf-8")


def people(rng, n):
    seen, out = set(), []
    while len(out) < n:
        f = rng.choice(FIRST)
        if f in seen:
            continue
        seen.add(f)
        out.append(f"{rng.choice(LAST)} {rng.choice(MID)} {f}")
    return out


def customers(rng, n):
    return [f"{rng.choice(['chị', 'anh', 'cô', 'chú', ''])} {rng.choice(FIRST)} {rng.choice(['', 'Q1', 'chợ', 'hẻm 5', 'xóm mới', ''])}".strip()
            for _ in range(n)]


def month_range(y, m, as_of):
    s = date(y, m, 1)
    e = min(date(y, m, cal.monthrange(y, m)[1]), as_of)
    return s, e


def pct(a, b):
    return round(100 * a / b, 2) if b else None


def rnd_month(shop, k=1):
    ms = shop.months()[:-1]
    return shop.rng.sample(ms, k) if k > 1 else shop.rng.choice(ms)


# ---------------------------------------------------------------- nail salon
def nail(shop: Shop):
    rng = shop.rng
    staff = people(rng, 4)
    comm = {s: rng.choice([25, 28, 30, 33, 35, 40]) for s in staff}
    services = {"sơn gel": 120000, "sơn thường": 60000, "cắt da": 40000, "đắp bột": 250000, "nối mi": 200000,
                "gội đầu": 50000, "chà gót": 80000, "vẽ móng": 90000, "tháo gel": 30000, "dưỡng tay": 70000}
    custs = customers(rng, 140)
    tickets = []  # (day, cust, [services], staff, money, note)
    d = shop.start
    while d <= shop.end:
        for _ in range(rng.randint(4, 14) + (6 if d.weekday() >= 5 else 0)):
            sv = rng.sample(list(services), rng.choice([1, 1, 2, 2, 3]))
            money = sum(services[s] for s in sv)
            note = rng.choices(["", "khách quen", "huỷ", "tip 20k", "đặt lịch"], [70, 10, 4, 8, 8])[0]
            tickets.append((d, rng.choice(custs), sv, rng.choice(staff), money, note))
        d += timedelta(days=1)
    rows = [(t[0], [shop.day(t[0]), t[1], " + ".join(t[2]), shop.nick(t[3]), shop.money(t[4]), t[5]]) for t in tickets]
    shop.month_sheets("SoKhach.xlsx", ["Ngày", "Khách", "Làm", "Thợ", "Tiền", "Ghi chú"], rows, "Sổ khách")
    shop.files["DanhSachTho.xlsx"] = [("Thợ", ["Họ tên", "Hoa hồng (%)"], [[s, comm[s]] for s in staff])]
    shop.files["BangGia.xlsx"] = [("Giá", ["Dịch vụ", "Giá"], [[k, v] for k, v in services.items()])]
    shop.readme = [f"# Dữ liệu {shop.bid}", "",
                   "Tiệm nail chủ tự ghi sổ khách trên Excel, mỗi tháng một sheet: mỗi dòng một lượt khách (một phiếu). "
                   "Ô Làm ghi mọi dịch vụ của phiếu, nối bằng dấu +. Tiền là tổng cả phiếu. Thợ ghi theo tên gọi; "
                   "DanhSachTho.xlsx có họ tên và phần trăm hoa hồng của thợ.", "",
                   "## Quy ước", "- Phiếu có Ghi chú `huỷ` là khách huỷ, không thu tiền, không tính.",
                   "- Hoa hồng của thợ = phần trăm hoa hồng × tổng Tiền các phiếu (không huỷ) thợ làm trong kỳ.",
                   f"- Dữ liệu có đến hết {shop.end.strftime('%d/%m/%Y')}."]
    ok = [t for t in tickets if t[5] != "huỷ"]
    end = shop.end
    for y, m in rnd_month(shop, 4):
        s, e = month_range(y, m, end)
        T = [t for t in ok if s <= t[0] <= e]
        st = rng.choice(staff)
        mine = [t for t in T if t[3] == st]
        shop.ask(f"Tháng {m}/{y} thợ {st} được bao nhiêu tiền hoa hồng?", end,
                 {"type": "number", "answer": round(comm[st] * sum(t[4] for t in mine) / 100)})
        st = rng.choice(staff)
        shop.ask(f"Tháng {m}/{y} thợ {st} làm được bao nhiêu phiếu?", end,
                 {"type": "number", "answer": sum(t[3] == st for t in T)})
        shop.ask(f"Doanh thu tháng {m}/{y} của tiệm là bao nhiêu?", end, {"type": "number", "answer": sum(t[4] for t in T)})
        sv = rng.choice(list(services))
        shop.ask(f"Tháng {m}/{y} có bao nhiêu phiếu có làm {sv}?", end,
                 {"type": "number", "answer": sum(sv in t[2] for t in T)})
        by = {x: sum(t[4] for t in T if t[3] == x) for x in staff}
        shop.ask(f"Tháng {m}/{y} thợ nào làm ra nhiều tiền nhất?", end,
                 {"type": "string", "answer": max(staff, key=lambda x: (by[x], x))})
        rows_ = sorted(([x, round(comm[x] * by[x] / 100)] for x in staff), key=lambda r: (-r[1], r[0]))
        shop.ask(f"Cho bảng hoa hồng từng thợ tháng {m}/{y}, xếp từ cao xuống thấp", end,
                 {"type": "table", "answer": {"columns": ["Thợ", "Hoa hồng"], "rows": rows_}})
        shop.ask(f"Tháng {m}/{y} trung bình một phiếu thu bao nhiêu tiền?", end,
                 {"type": "number", "answer": round(sum(t[4] for t in T) / len(T))})
        wd = rng.randint(0, 6)
        name = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"][wd]
        days = [s + timedelta(i) for i in range((e - s).days + 1) if (s + timedelta(i)).weekday() == wd]
        shop.ask(f"Tháng {m}/{y} trung bình mỗi {name} tiệm có mấy lượt khách?", end,
                 {"type": "number", "answer": round(sum(t[0].weekday() == wd for t in T) / len(days), 2)})
    y, m = end.year, end.month
    s, e = month_range(y, m, end)
    T = [t for t in ok if s <= t[0] <= e]
    st = rng.choice(staff)
    shop.ask(f"Tháng này thợ {st} làm được tổng bao nhiêu tiền rồi?", end,
             {"type": "number", "answer": sum(t[4] for t in T if t[3] == st)})
    shop.ask("Tháng này có bao nhiêu phiếu bị huỷ?", end,
             {"type": "number", "answer": sum(1 for t in tickets if s <= t[0] <= e and t[5] == "huỷ")})


# ------------------------------------------------- appliance store, instalments
def appliance(shop: Shop):
    rng = shop.rng
    items = [("TL Pana 322", "Tủ lạnh Panasonic 322L", "tủ lạnh", 12900000), ("TL Sam 236", "Tủ lạnh Samsung 236L", "tủ lạnh", 7490000),
             ("MG LG 9kg", "Máy giặt LG 9kg", "máy giặt", 8990000), ("MG Toshi 8", "Máy giặt Toshiba 8kg", "máy giặt", 6590000),
             ("ML Daikin 1HP", "Máy lạnh Daikin 1HP", "máy lạnh", 10200000), ("ML Casper 1.5", "Máy lạnh Casper 1.5HP", "máy lạnh", 8400000),
             ("TV Sony 55", "Tivi Sony 55 inch", "tivi", 15900000), ("TV TCL 43", "Tivi TCL 43 inch", "tivi", 5990000),
             ("Nồi cơm Sharp", "Nồi cơm điện Sharp 1.8L", "gia dụng", 890000), ("Quạt Senko", "Quạt đứng Senko", "gia dụng", 450000)]
    custs = [f"{rng.choice(LAST)} {rng.choice(FIRST)}" for _ in range(90)]
    sales, contracts, pays = [], [], []
    stt = 0
    d = shop.start
    while d <= shop.end:
        for _ in range(rng.randint(0, 4)):
            stt += 1
            k = rng.choice(custs)
            lines = rng.sample(items, rng.choice([1, 1, 1, 2]))
            note = rng.choices(["", "trả góp", "khách trả lại"], [70, 25, 5])[0]
            for it in lines:
                price = it[3] - rng.choice([0, 0, 100000, 200000])
                sales.append((d, stt, k, it, price, note))
            if note == "trả góp":
                total = sum(p for dd, s, kk, it, p, n in sales if s == stt)
                pre = round(total * rng.choice([0.2, 0.3, 0.4]) / 100000) * 100000
                n = rng.choice([6, 9, 12])
                per = round((total - pre) / n / 1000) * 1000
                cid = f"HD{stt:04d}"
                contracts.append((cid, d, k, total, pre, n, per))
                late = rng.random() < 0.3
                for i in range(1, n + 1):
                    due = d.replace(day=1) + timedelta(days=32 * i)
                    due = due.replace(day=min(d.day, cal.monthrange(due.year, due.month)[1]))
                    if due > shop.end or (late and i > rng.randint(1, n)):
                        break
                    pays.append((due + timedelta(days=rng.choice([0, 0, 1, 3, -2])), cid, per))
        d += timedelta(days=1)
    rows = [(r[0], [shop.day(r[0]), r[1], r[2], r[3][0] if rng.random() < 0.8 else r[3][1], shop.money(r[4]), r[5]]) for r in sales]
    shop.month_sheets("SoBan.xlsx", ["Ngày", "STT", "Khách", "Hàng", "Tiền", "Ghi chú"], rows, "Sổ bán")
    shop.files["SoBan.xlsx"].insert(0, ("Ghi tắt", ["Ghi tắt", "Tên hàng", "Loại"], [[a, b, c] for a, b, c, _ in items]))
    shop.files["TraGop.xlsx"] = [
        ("Hợp đồng", ["Mã HĐ", "Ngày", "Khách", "Giá trị", "Trả trước", "Số kỳ", "Góp/tháng"],
         [[c[0], shop.day(c[1]), c[2], c[3], c[4], c[5], c[6]] for c in contracts]),
        ("Thu góp", ["Ngày thu", "Mã HĐ", "Số tiền"], [[shop.day(p[0]), p[1], p[2]] for p in sorted(pays)])]
    shop.readme = [f"# Dữ liệu {shop.bid}", "",
                   "Cửa hàng điện máy ghi sổ bán (sheet `Ghi tắt` cho tên đầy đủ và loại của từng cách ghi tắt, mỗi tháng "
                   "một sheet) và sổ trả góp (sheet hợp đồng và sheet thu góp từng kỳ).", "",
                   "## Quy ước",
                   "- Các dòng cùng **STT** là một đơn. Đơn có Ghi chú `khách trả lại` không tính doanh thu.",
                   "- Hàng ghi tắt hoặc ghi tên đầy đủ; tra sheet `Ghi tắt`.",
                   "- Trả góp: kỳ thứ i đến hạn vào cùng ngày trong tháng với ngày hợp đồng, i tháng sau ngày hợp đồng. "
                   "Kỳ quá hạn: đã đến hạn (ngày hạn trước hôm nay) mà tổng tiền đã thu của hợp đồng chưa đủ số kỳ đó.",
                   "- Tiền góp còn lại của hợp đồng = Giá trị − Trả trước − tổng tiền đã thu.",
                   f"- Dữ liệu có đến hết {shop.end.strftime('%d/%m/%Y')}."]
    ok = [r for r in sales if r[5] != "khách trả lại"]
    end = shop.end
    for y, m in rnd_month(shop, 4):
        s, e = month_range(y, m, end)
        T = [r for r in ok if s <= r[0] <= e]
        cat = rng.choice(["tủ lạnh", "máy giặt", "máy lạnh", "tivi"])
        shop.ask(f"Tháng {m}/{y} bán được bao nhiêu cái {cat}?", end, {"type": "number", "answer": sum(r[3][2] == cat for r in T)})
        tot = sum(r[4] for r in T)
        shop.ask(f"Tháng {m}/{y} {cat} chiếm bao nhiêu % doanh thu?", end,
                 {"type": "percent", "answer": pct(sum(r[4] for r in T if r[3][2] == cat), tot)})
        it = rng.choice(items)
        shop.ask(f"Tháng {m}/{y} mặt hàng {it[1]} bán được bao nhiêu tiền?", end,
                 {"type": "number", "answer": sum(r[4] for r in T if r[3] == it)})
        n_orders = len({r[1] for r in T})
        shop.ask(f"Tháng {m}/{y} trung bình mỗi đơn bao nhiêu tiền?", end, {"type": "number", "answer": round(tot / n_orders)})
        shop.ask(f"Tháng {m}/{y} có bao nhiêu đơn mua trả góp?", end,
                 {"type": "number", "answer": len({r[1] for r in T if r[5] == "trả góp"})})
    for _ in range(5):
        a = shop.start + timedelta(days=rng.randint(120, (shop.end - shop.start).days))
        paid = {}
        for p in pays:
            if p[0] <= a:
                paid[p[1]] = paid.get(p[1], 0) + p[2]
        live = [c for c in contracts if c[1] <= a]
        remain = sum(c[3] - c[4] - paid.get(c[0], 0) for c in live)
        shop.ask("Tính tới hôm nay các hợp đồng trả góp còn bao nhiêu tiền chưa góp, tính cả kỳ chưa tới hạn?", a,
                 {"type": "number", "answer": remain})
        over_amt, over_k = 0, set()
        for c in live:
            n_due = 0
            for i in range(1, c[5] + 1):
                due = c[1].replace(day=1) + timedelta(days=32 * i)
                due = due.replace(day=min(c[1].day, cal.monthrange(due.year, due.month)[1]))
                if due < a:
                    n_due = i
            owed = n_due * c[6] - paid.get(c[0], 0)
            if n_due and owed > 0:
                over_amt += owed
                over_k.add(c[2])
        shop.ask("Đến hôm nay có mấy khách đang có kỳ góp quá hạn?", a, {"type": "number", "answer": len(over_k)})
        shop.ask("Tới hôm nay tổng tiền góp quá hạn chưa thu là bao nhiêu?", a, {"type": "number", "answer": over_amt})


# ---------------------------------------------------------------- laundry
def laundry(shop: Shop):
    rng = shop.rng
    price = {"giặt sấy": 15000, "giặt hấp": 45000, "ủi": 10000, "giặt chăn": 60000}
    custs = [(f"{rng.choice(['chị', 'anh', 'cô', ''])} {rng.choice(FIRST)}".strip(), f"09{rng.randint(10000000, 99999999)}") for _ in range(120)]
    T = []
    d = shop.start
    while d <= shop.end:
        for _ in range(rng.randint(5, 16)):
            c = rng.choice(custs)
            sv = rng.choices(list(price), [60, 10, 20, 10])[0]
            kg = round(rng.uniform(1.5, 9), 1) if sv in ("giặt sấy", "ủi") else rng.randint(1, 3)
            money = round(price[sv] * kg / 1000) * 1000
            back = d + timedelta(days=rng.choice([1, 1, 2, 3]))
            took = back <= shop.end - timedelta(days=rng.choice([0, 2, 5])) and rng.random() < 0.96
            T.append((d, c, sv, kg, money, back, took))
        d += timedelta(days=1)
    rows = [(t[0], [shop.day(t[0]), t[1][0], t[1][1], t[3], t[2], shop.money(t[4]), shop.day(t[5]), "x" if t[6] else ""]) for t in T]
    shop.month_sheets("SoNhanDo.xlsx", ["Ngày nhận", "Khách", "SĐT", "Kg/Cái", "Dịch vụ", "Tiền", "Ngày hẹn trả", "Đã lấy"], rows, "Sổ nhận đồ")
    shop.readme = [f"# Dữ liệu {shop.bid}", "",
                   "Tiệm giặt ủi ghi sổ nhận đồ, mỗi tháng một sheet, mỗi dòng một phiếu. Kg/Cái là số kg (giặt sấy, ủi) "
                   "hoặc số cái (giặt hấp, giặt chăn). Đã lấy đánh `x` khi khách đã lấy đồ.", "",
                   "## Quy ước", "- Phiếu tính vào kỳ theo ngày nhận. Khách nhận diện theo số điện thoại.",
                   f"- Dữ liệu có đến hết {shop.end.strftime('%d/%m/%Y')}."]
    end = shop.end
    for y, m in rnd_month(shop, 4):
        s, e = month_range(y, m, end)
        M = [t for t in T if s <= t[0] <= e]
        shop.ask(f"Tháng {m}/{y} tiệm nhận tổng cộng bao nhiêu kg đồ giặt sấy?", end,
                 {"type": "number", "answer": round(sum(t[3] for t in M if t[2] == "giặt sấy"), 2)})
        sv = rng.choice(list(price))
        shop.ask(f"Tháng {m}/{y} dịch vụ {sv} thu được bao nhiêu tiền?", end, {"type": "number", "answer": sum(t[4] for t in M if t[2] == sv)})
        shop.ask(f"Tháng {m}/{y} {sv} chiếm mấy % doanh thu?", end,
                 {"type": "percent", "answer": pct(sum(t[4] for t in M if t[2] == sv), sum(t[4] for t in M))})
        shop.ask(f"Tháng {m}/{y} có bao nhiêu khách gửi đồ từ 2 lần trở lên?", end,
                 {"type": "number", "answer": sum(1 for c in {t[1][1] for t in M} if sum(t[1][1] == c for t in M) >= 2)})
        shop.ask(f"Tháng {m}/{y} trung bình mỗi phiếu giặt sấy bao nhiêu kg?", end,
                 {"type": "number", "answer": round(sum(t[3] for t in M if t[2] == "giặt sấy") / max(1, sum(t[2] == "giặt sấy" for t in M)), 2)})
    shop.ask("Hiện còn bao nhiêu phiếu khách chưa lấy đồ?", end, {"type": "number", "answer": sum(not t[6] for t in T)})
    top = {}
    for t in T:
        if t[0].year == end.year and t[0].month == end.month:
            top[t[1]] = top.get(t[1], 0) + t[4]
    best = max(top, key=lambda c: (top[c], c[1]))
    shop.ask("Tháng này khách nào (số điện thoại) trả nhiều tiền nhất?", end, {"type": "string", "answer": best[1]})


# ---------------------------------------------------------------- gym
def gym(shop: Shop):
    rng = shop.rng
    packs = {"1 tháng": (1, 450000), "3 tháng": (3, 1200000), "6 tháng": (6, 2200000), "12 tháng": (12, 3900000)}
    pts = people(rng, 3)
    comm = {p: rng.choice([10, 12, 15]) for p in pts}
    members, subs, checks = [], [], []
    for i in range(160):
        members.append((f"HV{i + 1:03d}", f"{rng.choice(LAST)} {rng.choice(MID)} {rng.choice(FIRST)}"))
    for mid, _ in members:
        d = shop.start + timedelta(days=rng.randint(0, 200))
        while d <= shop.end:
            p = rng.choices(list(packs), [40, 30, 20, 10])[0]
            pt = rng.choice(pts + [None, None])
            subs.append((d, mid, p, packs[p][1], pt))
            last = d.replace(day=1) + timedelta(days=31 * packs[p][0])
            stop = (d + timedelta(days=30 * packs[p][0]))
            for k in range((stop - d).days):
                if rng.random() < 0.25 and d + timedelta(k) <= shop.end:
                    checks.append((d + timedelta(k), mid))
            if rng.random() < 0.35:
                break
            d = stop + timedelta(days=rng.choice([0, 0, 3, 20]))
    def end_of(s):
        return s[0] + timedelta(days=30 * packs[s[2]][0] - 1)
    rows = [(s[0], [shop.day(s[0]), s[1], s[2], shop.money(s[3]), shop.nick(s[4]) if s[4] else ""]) for s in subs]
    shop.month_sheets("DangKy.xlsx", ["Ngày đăng ký", "Mã HV", "Gói", "Tiền", "PT"], rows, "Đăng ký gói tập")
    shop.files["HoiVien.xlsx"] = [("Hội viên", ["Mã HV", "Họ tên"], [list(m) for m in members]),
                                  ("PT", ["Họ tên", "Hoa hồng (%)"], [[p, comm[p]] for p in pts])]
    shop.files["CheckIn.xlsx"] = [("Check-in", ["Ngày", "Mã HV"], [[shop.day(c[0]), c[1]] for c in sorted(checks)])]
    shop.readme = [f"# Dữ liệu {shop.bid}", "",
                   "Phòng gym ghi sổ đăng ký gói tập (mỗi tháng một sheet), danh sách hội viên và PT, và sổ check-in.", "",
                   "## Quy ước", "- Gói N tháng có hiệu lực 30×N ngày kể từ ngày đăng ký (tính cả ngày đăng ký).",
                   "- Hội viên đang tập tại một ngày: có gói còn hiệu lực ngày đó.",
                   "- PT ghi theo tên gọi; hoa hồng PT = phần trăm × tổng Tiền các gói có PT đó, đăng ký trong kỳ.",
                   f"- Dữ liệu có đến hết {shop.end.strftime('%d/%m/%Y')}."]
    end = shop.end
    for y, m in rnd_month(shop, 4):
        s, e = month_range(y, m, end)
        S = [x for x in subs if s <= x[0] <= e]
        shop.ask(f"Tháng {m}/{y} thu tiền gói tập được bao nhiêu?", end, {"type": "number", "answer": sum(x[3] for x in S)})
        p = rng.choice(pts)
        shop.ask(f"Tháng {m}/{y} PT {p} được hoa hồng bao nhiêu?", end,
                 {"type": "number", "answer": round(comm[p] * sum(x[3] for x in S if x[4] == p) / 100)})
        pk = rng.choice(list(packs))
        shop.ask(f"Tháng {m}/{y} có bao nhiêu lượt đăng ký gói {pk}?", end, {"type": "number", "answer": sum(x[2] == pk for x in S)})
        C = [c for c in checks if s <= c[0] <= e]
        shop.ask(f"Tháng {m}/{y} có tổng cộng bao nhiêu lượt check-in?", end, {"type": "number", "answer": len(C)})
        cnt = {}
        for c in C:
            cnt[c[1]] = cnt.get(c[1], 0) + 1
        best = max(cnt, key=lambda k: (cnt[k], [-ord(ch) for ch in k]))
        best = min((k for k in cnt if cnt[k] == cnt[best]))
        shop.ask(f"Tháng {m}/{y} hội viên nào đi tập nhiều nhất (họ tên)?", end,
                 {"type": "string", "answer": dict(members)[best]})
    for _ in range(4):
        a = shop.start + timedelta(days=rng.randint(150, (shop.end - shop.start).days))
        act = {x[1] for x in subs if x[0] <= a <= end_of(x)}
        shop.ask("Hôm nay phòng tập có bao nhiêu hội viên đang còn gói tập?", a, {"type": "number", "answer": len(act)})
        soon = {x[1] for x in subs if a < end_of(x) <= a + timedelta(days=7)
                and not any(y[1] == x[1] and y[0] > x[0] and y[0] <= a for y in subs)}
        shop.ask("Có bao nhiêu hội viên hết hạn gói trong 7 ngày tới (sau hôm nay)?", a, {"type": "number", "answer": len(soon)})


TYPES = {"nail": nail, "appliance": appliance, "laundry": laundry, "gym": gym}

RULES = """
### Dịch vụ ghi theo phiếu (tiệm nail, giặt ủi, phòng tập)
| Luật | Mặc định |
|---|---|
| Phiếu, lượt khách | mỗi dòng sổ là một phiếu; phiếu huỷ (ghi chú huỷ) không tính |
| Doanh thu dịch vụ | tổng Tiền các phiếu không huỷ, theo ngày ghi trên phiếu |
| Hoa hồng thợ, PT | phần trăm hoa hồng × tổng Tiền các phiếu (gói) người đó làm trong kỳ, làm tròn đến đồng |
| Thợ, PT ghi theo tên gọi | `a Lan`, `A.Lan`, `Lan` là cùng một người: người trong danh sách có tên cuối là Lan |
| Trung bình mỗi thứ X trong tháng | số phiếu các ngày thứ X trong kỳ chia số ngày thứ X trong kỳ, làm tròn 2 chữ số |
| Trung bình tiền | làm tròn đến đồng |

### Trả góp
| Luật | Mặc định |
|---|---|
| Kỳ đến hạn | kỳ thứ i đến hạn cùng ngày trong tháng với ngày hợp đồng, i tháng sau |
| Kỳ quá hạn | ngày hạn trước hôm nay mà tiền đã thu của hợp đồng chưa đủ đến kỳ đó |
| Tiền góp còn lại | giá trị hợp đồng − trả trước − tiền đã thu đến hôm nay |
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--per-type", type=int, default=2)
    ap.add_argument("--rulebook", type=Path, default=Path("data/train/rulebook.md"))
    ap.add_argument("--calendar", type=Path, default=Path("data/train/calendar.csv"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rb = a.rulebook.read_text(encoding="utf-8").replace("(bộ train)", "(bộ synthetic)")
    rb = rb.replace("## 7. Không trả lời được", RULES.strip() + "\n\n## 7. Không trả lời được", 1)
    (a.out / "rulebook.md").write_text(rb, encoding="utf-8")
    shutil.copy(a.calendar, a.out / "calendar.csv")
    qs, ans, n = [], [], 0
    for t, fn in TYPES.items():
        for k in range(a.per_type):
            n += 1
            rng = random.Random(f"{a.seed}-{t}-{k}")
            end = date(2026, rng.choice([3, 5, 7, 8]), rng.choice([10, 20, 28]))
            shop = Shop(f"syn_{n:03d}", rng, date(end.year - 1, end.month, 1), end)
            fn(shop)
            shop.write(a.out)
            for q, as_of, answer in shop.qa:
                if answer.get("answer") is None:
                    continue
                qid = "q_" + hashlib.sha1(f"{shop.bid}|{q}|{as_of}".encode()).hexdigest()[:12]
                qs.append({"id": qid, "business_id": shop.bid, "question": q, "as_of_date": as_of.isoformat()})
                ans.append({"id": qid, **answer, "alias": []})
            print(shop.bid, t, len(shop.qa), "questions")
    with open(a.out / "questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qs)
    with open(a.out / "answers.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in ans)
    print("total", len(qs))


if __name__ == "__main__":
    main()
