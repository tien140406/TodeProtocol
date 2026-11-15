"""Rule signals for unanswerable questions (rulebook §7). Signals only: the decision combines them with candidates."""
import re
from datetime import date

from datamate import periods as P
from datamate.cleaners import norm_key
from datamate.linking import normalize_question, telex_fold
from datamate.loader import Business

_SEP = r"\s*(?:/|-|nam)\s*"
_MONTH_Y = re.compile(rf"thang (\d{{1,2}}){_SEP}(\d{{4}})")
_MONTH = re.compile(r"thang (\d{1,2})\b")
_QUARTER_Y = re.compile(rf"quy (\d){_SEP}(\d{{4}})")
_QUARTER = re.compile(r"quy (\d)\b")
_DAY = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_PREV_MONTH = re.compile(r"(so voi|so vs|so) thang (lien )?(truoc|trc)|thang truoc")
_SAME_LAST_YEAR = re.compile(r"cung ky nam (ngoai|truoc)")

_SUBJECTIVE = re.compile(r"tan tam|lanh nghe|tay nghe|le phep|chu dao|quy men|hay khen|\bkhen\b|than thien"
                         r"|nen uong|lieu dung|moi lan may vien|uy tin nhat")

# capability -> (question pattern, schema pattern); flag when the question needs it and the shop never records it
_CAPS = {
    # 'đường' only after o/khach/nha/tai: food names ('trân châu đường đen', 'dương châu') fold to 'duong' too
    "address": (r"\b(o|khach|nha|tai|pho) duong [a-z]|dia chi|nha o", r"dia chi|addr|address"),
    "gender": (r"khach (nu|nam)\b(?! ?(ngoai|nay|truoc|\d))|gioi tinh", r"gioi tinh|gender|\bphai\b"),
    "stock": (r"ton kho|con ton|trong kho|gia tri hang ton|het hang", r"\bton\b|\bkho\b|stock"),
    "import": (r"nhap hang|nhap vao|gia nhap|tien nhap|phieu nhap|nha cung cap", r"\bnhap\b|nha cung cap|\bncc\b"),
    "debt": (r"\bno\b|cong no|ghi no|tra no|thu no|mua chiu|con thieu", r"\bno\b|cong no|con lai|thanh toan|da tra|khach tra|phai tra"),
    "expiry": (r"han dung|het han|han su dung", r"\bhan\b"),
    "cost": (r"gia von|lai gop|loi gop|lai rong", r"\bvon\b|\bcost\b"),
    "channel": (r"qua dien thoai|zalo|facebook|shopee|tiktok|tai quay|ban qua|kenh ban", r"\bkenh\b|ban qua|\bnguon\b|channel|\bsan\b"),
    "payment": (r"\bcod\b|tien mat|chuyen khoan|vi dien tu|hinh thuc thanh toan", r"thanh toan|phuong thuc|hinh thuc|\btt\b|payment"),
    "reason": (r"tra (hang )?vi|huy vi|ly do", r"ly do|nguyen nhan|reason|ghi chu"),
    "customer_group": (r"nhom khach|khach (than thiet|vip|si)\b", r"\bnhom\b|hang khach|loai khach|phan loai"),
}


def _scan(s: str, rules, taken: list) -> list[tuple[int, str, tuple]]:
    """Apply (regex, make(m) -> (label, period)) rules in order; a span matched once is not matched again."""
    found = []
    for rx, make in rules:
        for m in rx.finditer(s):
            if any(m.start() < b and m.end() > a for a, b in taken):
                continue
            try:
                found.append((m.start(), *make(m)))
                taken.append((m.start(), m.end()))
            except ValueError:  # month 13, day 31/02...
                continue
    return found


def _explicit_rules(as_of: date):
    def my(m, y):
        return f"tháng {int(m)}/{y}", P.month(y, int(m))

    def qy(q, y):
        return f"quý {int(q)}/{y}", P.quarter(y, int(q))

    return [
        (_MONTH_Y, lambda m: my(m[1], int(m[2]))),
        (_QUARTER_Y, lambda m: qy(m[1], int(m[2]))),
        (_DAY, lambda m: (f"ngày {int(m[1]):02d}/{int(m[2]):02d}/{m[3]}", P.day(date(int(m[3]), int(m[2]), int(m[1]))))),
        (_MONTH, lambda m: my(m[1], P.month_no_year(int(m[1]), as_of))),
        (_QUARTER, lambda m: qy(m[1], P.quarter_no_year(int(m[1]), as_of))),
    ]


def mentioned_periods(q: str, as_of: date) -> list[P.Period]:
    """Explicit months, quarters and days in the question, in order of appearance."""
    return [p for _, _, p in sorted(_scan(telex_fold(q), _explicit_rules(as_of), []))]


_TODAY = r"(hom nay|bua nay|nay)"
_CUMUL = " (cộng dồn từ đầu dữ liệu)"


def question_periods(q: str, as_of: date) -> list[tuple[str, tuple]]:
    """Every period the question names, resolved per rulebook §2: [(label, (start, end))]; start None = cumulative."""
    s = telex_fold(normalize_question(q))
    relative = [
        (re.compile(rf"tu (dau nam|ngay 0?1/0?1|0?1/0?1)( nam nay| nay)?( (toi|den) (het )?{_TODAY})?"),
         lambda m: ("từ đầu năm", P.ytd(as_of))),
        (re.compile(rf"(tu dau thang nay|tu dau thang|thang nay)( (toi|den) (het )?{_TODAY})?"),
         lambda m: ("tháng này", P.this_month(as_of))),
        (re.compile(r"\btuan nay\b"), lambda m: ("tuần này", P.this_week(as_of))),
        (re.compile(r"\btuan (truoc|roi|vua roi)\b"), lambda m: ("tuần trước", P.last_week(as_of))),
        (re.compile(r"\b(\d+) ngay (gan nhat|gan day|qua|vua qua)\b"), lambda m: (f"{m[1]} ngày gần nhất", P.last_n_days(as_of, int(m[1])))),
        (re.compile(r"\bquy nay\b"), lambda m: ("quý này", (P.quarter(as_of.year, (as_of.month - 1) // 3 + 1)[0], as_of))),
        (re.compile(r"(den|toi|tinh den) het (ngay )?(\d{1,2})/(\d{1,2})/(\d{4})|tinh den (ngay )?(\d{1,2})/(\d{1,2})/(\d{4})"),
         lambda m: _until(date(int(m[5] or m[9]), int(m[4] or m[8]), int(m[3] or m[7])))),
        # bare 'nay' is too loose here ('hết hạn từ nay đến ...'): only 'hôm nay' / 'bữa nay'
        (re.compile(r"(den|toi) het (ngay )?(hom nay|bua nay)|tinh den (hom nay|bua nay)|cuoi ngay (hom nay|bua nay)"
                    r"|\b(hom nay|bua nay)\b.*\b(con|ton)\b|\b(con|ton)\b.*\b(hom nay|bua nay)\b"),
         lambda m: (f"đến hết hôm nay{_CUMUL}", (None, as_of))),
        (re.compile(r"\b(hom qua|bua qua)\b"), lambda m: ("hôm qua", P.yesterday(as_of))),
        (re.compile(r"\b(hom nay|bua nay)\b"), lambda m: ("hôm nay", P.day(as_of))),
    ]
    taken = []
    found = _scan(s, relative, taken)
    if any(lbl == "tháng này" for _, lbl, _ in found):
        found += _scan(s, [(re.compile(r"(cung ky )?thang (truoc|roi)"),
                            lambda m: ("tháng trước cùng số ngày", P.prev_month_same_days(as_of)))], taken)
    prev_start = P.this_month(as_of)[0]
    found += _scan(s, [(re.compile(r"\bthang (truoc|roi)\b"),
                        lambda m: ("tháng trước", P.month(*(prev_start.year - 1, 12) if prev_start.month == 1
                                                           else (prev_start.year, prev_start.month - 1))))], taken)
    found += _scan(s, _explicit_rules(as_of), taken)
    return [(lbl, p) for _, lbl, p in sorted(found)]


def _until(d: date) -> tuple[str, tuple]:
    return f"đến hết {d.isoformat()}{_CUMUL}", (None, d)


def _required_periods(q: str, as_of: date) -> list[P.Period]:
    ps = mentioned_periods(q, as_of)
    s = telex_fold(q)
    if ps and _PREV_MONTH.search(s):
        y, m = ps[0][0].year, ps[0][0].month
        ps.append(P.month(y - 1, 12) if m == 1 else P.month(y, m - 1))
    if ps and _SAME_LAST_YEAR.search(s):
        ps.append(P.shift_year(ps[0]))
    return ps


def _schema_text(b: Business) -> str:
    cached = getattr(b, "_schema_text", None)
    if cached is None:
        parts = [b.readme]
        for t in b.tables.values():
            parts += [t.name, *map(str, t.df.columns), *t.descriptions.values()]
        cached = b._schema_text = telex_fold(" ".join(parts).replace("_", " "))
    return cached


def unanswerable_flags(q: str, as_of: date, b: Business) -> list[str]:
    s = telex_fold(q)
    flags = []
    # only the past side: future dates are legit (expiry windows) and data usually ends at as_of
    if b.data_start and any(P.clip_to_data(p, b.data_start, None) is None for p in _required_periods(q, as_of)):
        flags.append("period_outside_data")
    if _SUBJECTIVE.search(s):
        flags.append("subjective")
    schema = _schema_text(b)
    for cap, (qp, sp) in _CAPS.items():
        if re.search(qp, s) and not re.search(sp, schema):
            flags.append(f"missing:{cap}")
    return flags


# what the shop's data, as the rulebook library reads it, cannot answer (the README may still mention the word)
_DATA_CAPS = {
    "line_cost": (r"lai gop|loi gop|lai rong|loi nhuan|lai nhat|loi nhat|tien lai|tien loi",  # not "gia von": stock value uses the catalog cost
                  lambda s: s._line_cost() is None),  # §5: profit uses the cost written on the sale line, nothing else
    "lots": (r"han dung|het han|han su dung|\bhsd\b", lambda s: s.lots is None),
    "hour": (r"\bca (sang|chieu|toi)\b|gio cao diem|khung gio", lambda s: not s.df["hour"].notna().any()),
    "staff": (r"nhan vien|thu ngan|nguoi ban\b", lambda s: not s.df["staff"].notna().any()),
    "channel": (r"kenh ban|ban qua|qua (zalo|facebook|shopee|tiktok|dien thoai)|tai quay|\bonline\b",
                lambda s: not s.df["channel"].notna().any()),
    # train: shops that only record walk-in sales, or keep no stock / purchase / debt book, have these unanswerable
    "customer": (r"\bkhach (hang )?nao\b|\bai la khach|(so|bao nhieu|bnhiu|bn|may|dem so) khach\b|khach (da )?mua (tu|it nhat|tren|>=|≥|\d)"
                 r"|khach mua (nhieu|it) (don|lan)|% (so )?khach",
                 lambda s: not s.df["customer"].notna().any()),
    "stock": (r"ton kho|con ton|trong kho|\bkho con\b|ton cuoi", lambda s: s.stock is None and s.lots is None),
    "import": (r"nhap hang|nhap vao|gia nhap|tien nhap|phieu nhap|nha cung cap|\bnhap\b.*binh quan",
               lambda s: s.imports is None and s.lots is None),
    "debt": (r"con no|cong no|ghi no|tra no|thu no|mua chiu", lambda s: s.debt is None),
}


# a book the library cannot read still holds the data (a debt sheet with 'Nợ' / 'Đã trả' columns): no flag then,
# the code path reads it (public run I: 'no_data:debt' answered unanswerable on a shop with a debt sheet)
_BOOK = {"debt": r"nợ|trả góp|\bgóp\b", "import": r"nhập|nhà cung cấp|\bncc\b",
         "stock": r"tồn|\bkho\b", "lots": r"\blô\b|hạn dùng|hạn sử dụng|\bhsd\b"}  # accented: 'No.' is a row number
# accent-blind 'han dung' also reads 'hạn đúng' (due exactly on a date): accented questions must say 'hạn dùng'
_LOTS_ACCENTED = re.compile(r"hạn dùng|hết hạn|hạn sử dụng|\bhsd\b")


def _has_book(cap: str, sales) -> bool:
    rx = _BOOK.get(cap)
    if rx is None:
        return False
    # sheet / file names only: train catalogs carry 'Tồn nhỏ nhất' and debt-term 'Hạn nợ' columns with no such book
    return any(re.search(rx, str(name).lower()) for name in sales._tables)


def capability_flags(q: str, sales) -> list[str]:
    """Flags for questions the shop's own data cannot answer, judged on what the library reads (not on README words)."""
    if sales is None:
        return []
    s, out = telex_fold(q), []
    seen = sales.__dict__.setdefault("_shared", {}).setdefault("caps", {})  # per shop, not per day: computed once
    lowered = q.lower()
    for cap, (qp, lacks) in _DATA_CAPS.items():
        if not re.search(qp, s):
            continue
        if cap == "lots" and norm_key(lowered) != lowered and not _LOTS_ACCENTED.search(lowered):
            continue
        if _has_book(cap, sales):
            continue
        if cap not in seen:
            try:
                seen[cap] = bool(lacks(sales))
            except Exception:  # a helper that cannot be built says nothing either way
                seen[cap] = False
        if seen[cap]:
            out.append(f"no_data:{cap}")
    return out
