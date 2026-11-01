"""Rule signals for unanswerable questions (rulebook §7). Signals only: the decision combines them with candidates."""
import re
from datetime import date

from datamate import periods as P
from datamate.cleaners import norm_key
from datamate.linking import telex_fold
from datamate.loader import Business

_SEP = r"\s*(?:/|-|nam)\s*"
_MONTH_Y = re.compile(rf"thang (\d{{1,2}}){_SEP}(\d{{4}})")
_MONTH = re.compile(r"thang (\d{1,2})\b")
_QUARTER_Y = re.compile(rf"quy (\d){_SEP}(\d{{4}})")
_QUARTER = re.compile(r"quy (\d)\b")
_DAY = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_PREV_MONTH = re.compile(r"(so voi|so vs|so) thang (lien )?truoc|thang truoc")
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


def mentioned_periods(q: str, as_of: date) -> list[P.Period]:
    """Explicit months, quarters and days in the question, in order of appearance."""
    s = telex_fold(q)
    found = []  # (position, period)
    taken = []

    def free(m):
        return all(m.end() <= a or m.start() >= b for a, b in taken)

    for rx, make in [
        (_MONTH_Y, lambda m: P.month(int(m[2]), int(m[1]))),
        (_QUARTER_Y, lambda m: P.quarter(int(m[2]), int(m[1]))),
        (_DAY, lambda m: P.day(date(int(m[3]), int(m[2]), int(m[1])))),
        (_MONTH, lambda m: P.month(P.month_no_year(int(m[1]), as_of), int(m[1]))),
        (_QUARTER, lambda m: P.quarter(P.quarter_no_year(int(m[1]), as_of), int(m[1]))),
    ]:
        for m in rx.finditer(s):
            if not free(m):
                continue
            try:
                found.append((m.start(), make(m)))
                taken.append((m.start(), m.end()))
            except ValueError:  # month 13, day 31/02...
                continue
    return [p for _, p in sorted(found)]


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
