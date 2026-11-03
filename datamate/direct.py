"""Deterministic answers for plain core questions (whole-shop revenue, orders, growth...) via the sales library.

route() answers only when every word of the question is understood: any leftover word may be a filter
(a product, customer, channel, shift...) the library would ignore, so the question goes to the LLM path instead.
"""
import re
from datetime import date, timedelta

from datamate import periods as P
from datamate.linking import normalize_question, telex_fold
from datamate.sales import Sales
from datamate.unanswerable import question_periods

# words that carry no filter: question glue, shop words, period words, intent words
_VOCAB = set("""
co cho toi minh em e anh hoi xem giup gium dum coi check biet tinh hay la gi j bao nhieu bn may nhieu
ta a nha nhe nhi ha vay z oi voi vs so trong cua ve cac nhung nao duoc dc dat mot tren moi
cua hang shop tiem quan tong cong ca tat ban ra tien doanh thu % /
thang nam quy tuan ngay hom nay qua truoc roi vua gan day nhat tu dau den toi het rieng lien do ky cung ngoai trc
don bill hang hoa bi da huy trung binh mang ti ty le phan tram tang giam thay doi
chay sp san pham top liet ke ke sao cao
""".split())

_TOP_DAY = re.compile(r"\bngay nao\b.*\b(nhieu tien|doanh thu cao|ban dat|cao nhat)|\b(nhieu tien|doanh thu cao|ban dat)\b.*\bngay nao\b")
_CANCEL_RATE = re.compile(r"\bt[iy] le huy\b")
_CANCELLED = re.compile(r"\bhuy\b")
_GROWTH = re.compile(r"\b(tang|giam|thay doi)\b")
_PCT = re.compile(r"%|phan tram")
_AVG = re.compile(r"\b(trung binh|binh quan)\b")
_ORDERS = re.compile(r"\b(don|bill)\b")
_BEST = re.compile(r"\bban (chay|nhieu) nhat\b")
_REVENUE = re.compile(r"\bdoanh thu\b|\bban (duoc|dc|ra)?\s*(bao nhieu|bn|may) tien\b|\bbao nhieu tien\b")
_TOP_K = re.compile(r"\b(?:top|liet ke|cho toi|cho minh)?\s*(\d+) (?:mat hang|sp|san pham|hang)\b|\btop (\d+)\b")
_PREV = re.compile(r"\b(thang|ky) (lien )?(truoc|trc)( do)?\b")
_LAST_YEAR = re.compile(r"\bcung ky nam (ngoai|truoc|trc)\b|\bnam (ngoai|truoc)\b")


_NUMBERED = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{1,2}/\d{4}\b|\b(thang|quy) \d{1,2}(/\d{4}| nam \d{4})?\b|\b\d+ ngay\b"
                       r"|\btop \d+\b|\b\d+ (mat hang|sp|san pham|hang)\b")


def _text(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%/]+", " ", telex_fold(normalize_question(q)))).strip()


def _understood(s: str) -> bool:
    """Every word is known; numbers only inside periods or 'top k' (others are thresholds, prices, sizes)."""
    s = _NUMBERED.sub(" ", s.replace("mat hang", "hang").replace("gia tri", ""))
    return all(t in _VOCAB for t in s.split())


def _previous(label: str, p: tuple, as_of: date) -> tuple | None:
    """The period right before p, same kind (rulebook §2): month -> previous month, MTD -> same days last month."""
    s, e = p
    if label == "tháng này":
        return P.prev_month_same_days(as_of)
    if label.startswith("tháng "):
        y, m = (s.year - 1, 12) if s.month == 1 else (s.year, s.month - 1)
        return P.month(y, m)
    if label.startswith("quý "):
        y, q = (s.year - 1, 4) if s.month <= 3 else (s.year, (s.month - 1) // 3)
        return P.quarter(y, q)
    if s == e:
        return P.day(s - timedelta(days=1))
    return None


def _periods(q: str, s: str, as_of: date) -> list[tuple[str, tuple]]:
    # 'tháng trước' in 'so với tháng trước (đó)' is relative to the question's month, not to as_of: drop it here
    return [(lbl, p) for lbl, p in question_periods(q, as_of) if lbl not in ("tháng trước", "tháng trước cùng số ngày")]


def route(q: str, as_of: date, sales: Sales) -> dict | None:
    """{'type', 'answer'} for a plain core question, or None when it is not one (or the data can't say)."""
    s = _text(q)
    if not _understood(s):
        return None
    ps = _periods(q, s, as_of)
    if _GROWTH.search(s) and _PCT.search(s) and _REVENUE.search(s):
        if len(ps) == 2:
            cur, prev = ps[0][1], ps[1][1]
        elif len(ps) == 1 and _LAST_YEAR.search(s):
            cur, prev = ps[0][1], P.shift_year(ps[0][1])
        elif len(ps) == 1 and _PREV.search(s):
            cur, prev = ps[0][1], _previous(ps[0][0], ps[0][1], as_of)
        else:
            return None
        if prev is None or any(x[0] is None for x in (cur, prev)):
            return None
        v = sales.growth(cur, prev)
        return None if v is None else {"type": "percent", "answer": v}
    if len(ps) != 1 or ps[0][1][0] is None:
        return None
    a, b = ps[0][1]
    if not sales.order_count(a, b) and not _CANCELLED.search(s):
        return None  # nothing sold in the period: likely outside the data, let the unanswerable rules decide
    if _TOP_DAY.search(s):
        d = sales.top_day(a, b)
        return d and {"type": "date", "answer": d.isoformat()}
    if _CANCEL_RATE.search(s) and _PCT.search(s):
        v = sales.cancel_rate(a, b)
        return None if v is None else {"type": "percent", "answer": v}
    if _BEST.search(s):
        m = _TOP_K.search(s)
        k = int(m[1] or m[2]) if m else 1
        top = sales.best_sellers(a, b, k)
        if len(top) < k:
            return None
        return {"type": "list", "answer": top} if m else {"type": "string", "answer": top[0]}
    if _PCT.search(s) or _GROWTH.search(s):
        return None
    if _AVG.search(s) and _ORDERS.search(s):
        v = sales.avg_order_value(a, b)
        return None if v is None else {"type": "number", "answer": v}
    if _ORDERS.search(s) and not _REVENUE.search(s):
        if _CANCELLED.search(s):
            return {"type": "number", "answer": sales.cancelled_count(a, b)}
        return {"type": "number", "answer": sales.order_count(a, b)}
    if _REVENUE.search(s) and not _CANCELLED.search(s):
        return {"type": "number", "answer": sales.revenue(a, b)}
    return None
