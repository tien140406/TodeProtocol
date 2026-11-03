"""Deterministic answers for plain core questions (whole-shop revenue, orders, growth...) via the sales library.

route() answers only when every word of the question is understood: any leftover word may be a filter
(a product, customer, channel, shift...) the library would ignore, so the question goes to the LLM path instead.
"""
import re
from datetime import date, timedelta

import pandas as pd

from datamate import periods as P
from datamate.cleaners import norm_key
from datamate.linking import normalize_question, telex_fold
from datamate.sales import Sales, _half_up
from datamate.unanswerable import question_periods

# words that carry no filter: question glue, shop words, period words, intent words
_VOCAB = set("""
co cho toi minh em e anh hoi xem giup gium dum coi check biet tinh hay la gi j bao nhieu bn may nhieu
ta a nha nhe nhi ha vay z oi voi vs so trong cua ve cac nhung nao duoc dc dat mot tren moi
cua hang shop tiem quan tong cong ca tat ban ra tien doanh thu % /
thang nam quy tuan ngay hom nay qua truoc roi vua gan day nhat tu dau den toi het rieng lien do ky cung ngoai trc
don bill hang hoa bi da huy trung binh mang ti ty le phan tram tang giam thay doi
chay sp san pham top liet ke ke sao cao hon kem dem o
""".split())

_TOP_DAY = re.compile(r"\bngay nao\b.*\b(nhieu tien|doanh thu cao|ban dat|cao nhat)|\b(nhieu tien|doanh thu cao|ban dat)\b.*\bngay nao\b")
_CANCEL_RATE = re.compile(r"\bt[iy] le huy\b")
_CANCELLED = re.compile(r"\bhuy\b")
_GROWTH = re.compile(r"\b(tang|giam|thay doi|hon hay kem|hon kem)\b")
_PCT = re.compile(r"%|phan tram")
_AVG = re.compile(r"\b(trung binh|binh quan)\b")
_ORDERS = re.compile(r"\b(don|bill)\b")
_BEST = re.compile(r"\bban (chay|nhieu) nhat\b")
_REVENUE = re.compile(r"\bdoanh thu\b|\bban (duoc|dc|ra)?\s*(bao nhieu|bn|may) tien\b|\bbao nhieu tien\b")
_TOP_K = re.compile(r"\b(?:top|liet ke|cho toi|cho minh)?\s*(\d+) (?:mat hang|sp|san pham|hang)\b|\btop (\d+)\b")
_PREV = re.compile(r"\b(thang|ky) (lien )?(truoc|trc|roi)( do)?\b")
_LAST_YEAR = re.compile(r"\bcung ky nam (ngoai|truoc|trc)\b|\bnam (ngoai|truoc)\b")


_NUMBERED = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{1,2}/\d{4}\b|\b(thang|quy) \d{1,2}(/\d{4}| nam \d{4})?\b|\b\d+ ngay\b"
                       r"|\btop \d+\b|\b\d+ (mat hang|sp|san pham|hang)\b")


def _text(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%/]+", " ", telex_fold(normalize_question(q)))).strip()


def _understood(s: str, vocab: set = _VOCAB) -> bool:
    """Every word is known; numbers only inside periods or 'top k' (others are thresholds, prices, sizes)."""
    s = _NUMBERED.sub(" ", s.replace("mat hang", "hang").replace("gia tri", "").replace("trang thai", ""))
    return all(t in vocab for t in s.split())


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
        return route_filtered(q, s, as_of, sales)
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
    cancel_words = _CANCELLED.search(s) and _ORDERS.search(s) and not _REVENUE.search(s)  # '% đơn bị huỷ'
    if _PCT.search(s) and (_CANCEL_RATE.search(s) or cancel_words):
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


# ---- questions with filters: payment method, customer group, product group / ingredient / prescription, product ----
_FILTER_VOCAB = _VOCAB | set("chiem trong dong gop phan tu cua ca moi loai lan luot ben va so voi ban thu mua nha thuoc bang con lai"
                              .split())
_SHARE = re.compile(r"\b(chiem|t[iy] trong|dong gop|phan cua|t[iy] le (doanh thu|dthu))\b|\bbang (bao nhieu|bn|may) (%|phan tram)")
_LIST = re.compile(r"\b(moi loai|lan luot|moi ben)\b")
_SALES_MONEY = re.compile(r"\btien (ban|hang)\b|\bthu (duoc|dc)\b")

_PAY_CATS = [("cod", r"\bcod\b|thu ho"), ("debt", r"ghi no|\bdebt\b|cong no"),
             ("ewallet", r"vi dien tu|\bvi\b|wallet|momo|zalo ?pay|vnpay|shopee"),
             ("transfer", r"chuyen khoan|transfer|\bbank|\bck\b"), ("card", r"\bthe\b|\bcard\b|\bpos\b"),
             ("cash", r"tien mat|\bcash\b|tien tuoi|\btm\b")]
_PAY_Q = re.compile(r"(?:cac )?(?:don )?(?:tra|thanh toan) (?:bang|qua) (tien mat|tien tuoi|chuyen khoan|vi dien tu|cod|"
                    r"thu ho|the|quet the|ghi no)\b")
_CUST_Q = re.compile(r"(?:(?:cac )?don (?:cua )?|tu )?khach (?:hang )?(?:thuoc )?nhom ((?:[a-z0-9]+ ?){1,4})")
_GROUP_Q = re.compile(r"(?:cac )?(?:mat hang |thuoc |san pham |hang )?(?:thuoc )?nhom (?:hang (?:hoa )?)?((?:[a-z0-9]+ ?){1,5})")
_RX_Q = re.compile(r"(?:cac )?(?:mat )?(?:thuoc|hang) (khong )?(?:phai )?ke don|(tru) (?:cac )?thuoc ke don ra")
_INGR_Q = re.compile(r"(?:cac )?thuoc (?:co )?(?:hoat chat|chua) ((?:[a-z0-9]+ ?){1,8})")


def _fold(v) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%]+", " ", norm_key(v))).strip()


def _colfold(c: str) -> str:
    return _fold(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c)))  # 'DanhMuc', 'BanTheoDon' are column names too


def _pay_cat(v) -> str | None:
    f = _fold(v)
    return next((c for c, rx in _PAY_CATS if re.search(rx, f)), None)


def _value_columns(sales: Sales, name_rx: str | None = None):
    """(table, column, folded distinct values) of small text columns of the shop's tables."""
    for tb, df in sales._tables.items():
        for c in df.columns:
            if c == "_source" or (name_rx and not re.search(name_rx, _colfold(c))):
                continue
            vals = df[c].dropna()
            if len(vals) and vals.nunique() <= 60 and (vals.dtype == object or pd.api.types.is_string_dtype(vals)):
                yield tb, c, {_fold(x) for x in vals.unique()}


def _joined(sales: Sales, v, table, keys):
    try:
        return sales.with_catalog(v, table, keys)
    except ValueError:
        return None


def _attr_filter(sales: Sales, m, keys, name_rx=None):
    """Longest prefix of the captured words that is a value of a column joinable to the lines -> (mask_fn, end)."""
    words = m[1].split()
    probe = sales.df.head(2000)
    for n in range(len(words), 0, -1):
        phrase = " ".join(words[:n])
        for tb, col, vals in _value_columns(sales, name_rx):
            if phrase in vals and _joined(sales, probe, tb, keys) is not None:
                def mask(v, tb=tb, col=col, phrase=phrase):
                    return _joined(sales, v, tb, keys)[col].map(lambda x: pd.notna(x) and _fold(x) == phrase)
                return mask, m.start(1) + len(phrase)
    return None


def _payment_filter(sales: Sales, m):
    cat = _pay_cat(m[1])
    vals = sales.df["payment"].dropna().unique()
    cats = {x: _pay_cat(x) for x in vals}
    if not len(vals) or None in cats.values() or cat not in cats.values():
        return None  # no payment role, or a method we cannot classify: the LLM path decides
    keep = {x for x, c in cats.items() if c == cat}
    return (lambda v: v["payment"].isin(keep)), m.end()


def _rx_filter(sales: Sales, m):
    neg = bool(m[1] or m[2])  # 'không kê đơn', 'trừ thuốc kê đơn ra ... các mặt hàng còn lại'
    for tb, df in sales._tables.items():
        col = next((c for c in df.columns if re.search(r"ke don|theo don", _colfold(c))
                    and (pd.api.types.is_bool_dtype(df[c]) or set(df[c].dropna().unique()) <= {0, 1})), None)
        if col and _joined(sales, sales.df.head(2000), tb, ("code", "product")) is not None:
            def mask(v, tb=tb, col=col):  # rulebook: every product not marked prescription is 'không kê đơn'
                return _joined(sales, v, tb, ("code", "product"))[col].eq(1).fillna(False).astype(bool) != neg
            return mask, m.end()
    return None


def _product_filter(sales: Sales, s: str, taken: list):
    names = {_fold(x): x for x in sales.df["product"].dropna().unique()} if sales.has_lines else {}
    best = None
    for f, name in names.items():
        if len(f) < 4:
            continue
        for mm in re.finditer(rf"(?<!\w){re.escape(f)}(?!\w)", s):
            if not any(mm.start() < b and mm.end() > a for a, b in taken) and (best is None or len(f) > len(best[0])):
                best = (f, name, mm.start(), mm.end())
    if not best:
        return None
    f, name, a, b = best
    pre = re.search(r"(?:cac )?(?:mat hang|san pham|sp|mon|hang|thuoc) $", s[:a])
    return (lambda v: Sales.match(v["product"], name)), (pre.start() if pre else a), b


def _find_filters(s: str, sales: Sales):
    """[(start, end, mask_fn, kind)] in question order, or None when a filter is visible but cannot be resolved exactly."""
    found = []
    for kind, rx, make in (("payment", _PAY_Q, lambda m: _payment_filter(sales, m)),
                           ("customer", _CUST_Q, lambda m: _attr_filter(sales, m, ("customer",))),
                           ("rx", _RX_Q, lambda m: _rx_filter(sales, m)),
                           ("ingredient", _INGR_Q, lambda m: _attr_filter(sales, m, ("code", "product"), r"hoat chat|thanh phan")),
                           ("group", _GROUP_Q, lambda m: _attr_filter(sales, m, ("code", "product"), r"nhom|loai|danh muc"))):
        for m in rx.finditer(s):
            if any(m.start() < f[1] and m.end() > f[0] for f in found):
                continue
            r = make(m)
            if r is None:
                return None
            found.append((m.start(), r[1], r[0], kind))
    pf = _product_filter(sales, s, [f[:2] for f in found])
    if pf:
        found.append((pf[1], pf[2], pf[0], "product"))
    return sorted(found, key=lambda x: x[0])


def route_filtered(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Revenue, revenue share or order count restricted by filters the shop's data resolves exactly."""
    fs = _find_filters(s, sales)
    if not fs:
        return None
    rest = s
    for f in sorted(fs, key=lambda x: -x[0]):
        rest = rest[:f[0]] + " " + rest[f[1]:]
    if not _understood(rest, _FILTER_VOCAB):
        return None
    ps = list(dict.fromkeys(p for _, p in _periods(q, s, as_of)))  # 'tháng này ... tháng này' is one period
    if len(ps) != 1 or ps[0][0] is None or _GROWTH.search(rest) or _CANCELLED.search(rest):
        return None
    a, b = ps[0]
    v = sales.valid(a, b)
    if v.empty:
        return None
    masks = [f[2](v).to_numpy(dtype=bool) for f in fs]
    money = [int(_half_up(v.loc[mk, "amount"].sum())) for mk in masks]
    if len(fs) > 1:  # 'doanh thu đơn COD và đơn ví điện tử': one figure per filter, in question order
        same_kind = len({f[3] for f in fs}) == 1
        return {"type": "list", "answer": money} if same_kind and _REVENUE.search(rest) and not _PCT.search(rest) else None
    if _SHARE.search(rest) and (_PCT.search(rest) or re.search(r"t[iy] trong", rest)):
        total = sales.revenue(a, b)
        return {"type": "percent", "answer": _half_up(money[0] / total * 100, 2)} if total else None
    if _PCT.search(rest):
        return None
    if _AVG.search(rest) and _ORDERS.search(s):  # the customer filter may have taken "đơn của khách"
        n = v.loc[masks[0], "order"].nunique()
        return {"type": "number", "answer": int(_half_up(money[0] / n))} if n else None
    if _AVG.search(rest):
        return None
    if _REVENUE.search(rest) or _SALES_MONEY.search(rest):
        return {"type": "number", "answer": money[0]}
    if _ORDERS.search(rest):
        return {"type": "number", "answer": int(v.loc[masks[0], "order"].nunique())}
    return None
