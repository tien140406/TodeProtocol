"""Deterministic answers for plain core questions (whole-shop revenue, orders, growth...) via the sales library.

route() answers only when every word of the question is understood: any leftover word may be a filter
(a product, customer, channel, shift...) the library would ignore, so the question goes to the LLM path instead.
"""
import functools
import re
from datetime import date, timedelta

import pandas as pd

from datamate import periods as P
from datamate.linking import normalize_question, telex_fold
from datamate.sales import Sales, _half_up
from datamate.unanswerable import question_periods

# words that carry no filter: question glue, shop words, period words, intent words
_VOCAB = set("""
co cho toi minh em e anh hoi muon xem giup gium dum coi check biet tinh hay la gi j bao nhieu bn may nhieu
ta a nha nhe nhi ha vay z oi voi vs so trong cua ve cac nhung nao duoc dc dat mot tren moi
cua hang shop tiem quan tong cong ca tat ban ra tien doanh thu % /
thang nam quy tuan ngay hom nay qua truoc roi vua gan day nhat tu dau den toi het rieng lien do ky cung ngoai trc
don bill hang hoa bi da huy trung binh mang ti ty le phan tram tang giam thay doi
chay sp san pham top liet ke ke sao cao hon kem dem o hot chi truong xet theo
""".split())

_TOP_DAY = re.compile(r"\bngay nao\b.*\b(nhieu tien|doanh thu cao|ban dat|cao nhat)|\b(nhieu tien|doanh thu cao|ban dat)\b.*\bngay nao\b")
_CANCEL_RATE = re.compile(r"\bt[iy] le huy\b")
_CANCELLED = re.compile(r"\bhuy\b")
_GROWTH = re.compile(r"\b(tang|giam|thay doi|hon hay kem|hon kem)\b")
_PCT = re.compile(r"%|phan tram")
_AVG = re.compile(r"\b(trung binh|binh quan)\b")
_ORDERS = re.compile(r"\b(don|bill|order)\b")
_BEST = re.compile(r"\bban (chay|nhieu|duoc nhieu|dc nhieu) nhat\b|\b(hang|sp|san pham) (chay|hot) nhat\b|\bhot nhat\b"
                   r"|\bchay nhat\b")
_REVENUE = re.compile(r"\bdoanh thu\b|\bban (duoc|dc|ra)?\s*(bao nhieu|bn|may) tien\b|\bbao nhieu tien\b")
_TOP_K = re.compile(r"\b(?:top|liet ke|cho toi|cho minh)?\s*(\d+) (?:mat hang|sp|san pham|hang)\b|\btop (\d+)\b")
_PREV = re.compile(r"\b(thang|ky) (lien )?(truoc|trc|roi)( do)?\b")
_LAST_YEAR = re.compile(r"\bcung ky nam (ngoai|truoc|trc)\b|\bnam (ngoai|truoc)\b")


_NUMBERED = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{1,2}/\d{4}\b|\b(thang|quy) \d{1,2}(/\d{4}| nam \d{4})?\b|\b\d+ ngay\b"
                       r"|\btop \d+\b|\b\d+ (mat hang|sp|san pham|hang)\b|\b\d{1,2}/\d{1,2}\b")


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


# §6 phone and repair-shop routes: public v16b (without them) scored 0.678 vs 0.658 with them, i.e. they were
# mostly wrong; kept in the library, off in the router until they can be checked on questions with answers.
INDUSTRY_ROUTES = False


def route(q: str, as_of: date, sales: Sales) -> dict | None:
    """{'type', 'answer'} for a question the library answers exactly, or None (the LLM path takes it)."""
    s = _text(q)
    r = _route_phone(q, s, as_of, sales) if INDUSTRY_ROUTES and sales.phone is not None else None  # §6 phones before generic filters
    if r is not None:
        return r
    r = _route_plain(q, s, as_of, sales) if _understood(s) else route_filtered(q, s, as_of, sales)
    return r if r is not None else route_more(q, s, as_of, sales)


def _route_plain(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Whole-shop revenue, orders, growth, cancel rate, top day, best sellers over one period."""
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
_FILTER_VOCAB = _VOCAB | set("chiem trong dong gop phan tu cua ca moi loai lan luot ben va so voi ban thu mua nha thuoc bang con lai chenh lech thi"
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
_RX_Q = re.compile(r"(?:cac )?(?:mat )?(?:thuoc|hang) (khong )?(?:phai )?ke don|(tru) (?:cac )?thuoc ke don ra"
                   r"|(?:cac )?(?:mat )?(?:thuoc|hang) (khong) can (?:ke )?don(?: (?:cua )?bac si)?")
_INGR_Q = re.compile(r"(?:cac )?thuoc (?:co )?(?:hoat chat|chua) ((?:[a-z0-9]+ ?){1,8})")


@functools.lru_cache(maxsize=None)
def _fold(v) -> str:
    """A data value folded exactly like the question (_text): 'Pin Panasonic AA' must not lose its 'AA' to telex."""
    return _text(str(v))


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


_CHANNEL_CATS = [("zalo", r"zalo"), ("phone", r"phone|dien thoai|goi dien|hotline"), ("shopee", r"shopee"),
                 ("lazada", r"lazada"), ("tiktok", r"tiktok"), ("facebook", r"facebook|\bfb\b|messenger"),
                 ("grab", r"grab|shopeefood|baemin|gojek"), ("web", r"\bweb|website|online"),
                 ("store", r"store|tai quay|\bquay\b|cua hang|offline|truc tiep|tai cho")]
_CHANNEL_Q = re.compile(r"(?:cac )?(?:don )?(?:ban |dat )?(?:qua|tai|tren) (zalo oa|zalo|dien thoai|quay|cua hang|shopee|"
                        r"lazada|tiktok|facebook|fb|grab|website|web|online|app)\b")
_STAFF_Q = re.compile(r"(?:cac don )?(?:do )?(?:cua )?(?:nhan vien|nv|nguoi ban) (?:ma )?([a-z]{1,4}\d{1,4})\b")


def _channel_cat(v) -> str | None:
    f = _fold(v)
    return next((c for c, rx in _CHANNEL_CATS if re.search(rx, f)), None)


def _channel_filter(sales: Sales, m):
    cat = _channel_cat(m[1])
    vals = sales.df["channel"].dropna().unique() if sales.df["channel"] is not None else []
    cats = {x: _channel_cat(x) for x in vals}
    if not len(vals) or None in cats.values() or cat not in cats.values():
        return None  # no channel column, or a channel we cannot classify
    keep = {x for x, c in cats.items() if c == cat}
    return (lambda v: v["channel"].isin(keep)), m.end()


def _staff_names(sales: Sales) -> dict:
    """{folded staff name or code: staff value on the orders} (codes get names from a staff table if any)."""
    vals = [str(x) for x in sales.df["staff"].dropna().unique()]
    names = sales._names_for_codes(pd.Series(vals), sales._tables, "") or {}
    out = {_fold(v): v for v in vals}
    out.update({_fold(n): c for c, n in names.items() if c in vals})
    return out


def _staff_filter(sales: Sales, m):
    hit = _staff_names(sales).get(m[1])
    if hit is None:
        return None
    return (lambda v: v["staff"].astype(str) == hit), m.end()


def _staff_name_filter(sales: Sales, s: str, taken: list):
    """'nhân viên Bùi Dung Lan': a staff name written out."""
    m = re.search(r"\b(?:nhan vien|nguoi ban)\b", s)
    if not m:
        return None
    best = max(((n, v) for n, v in _staff_names(sales).items() if len(n) >= 5 and re.search(rf"\b{re.escape(n)}\b", s)),
               key=lambda x: len(x[0]), default=None)
    if not best:
        return None
    mm = re.search(rf"\b{re.escape(best[0])}\b", s)
    if any(mm.start() < b and mm.end() > a for a, b in taken):
        return None
    return (lambda v: v["staff"].astype(str) == best[1]), m.start(), mm.end()


_SHIFT_Q = re.compile(r"(?:rieng )?ca (sang|chieu)\b")
_SHIFTS = {"sang": (6, 13), "chieu": (14, 21)}  # rulebook: morning 06:00-13:59, afternoon 14:00-21:59, by creation time


def _shift_filter(sales: Sales, m):
    hour = sales.df["hour"]
    if hour is None or not hour.notna().any():
        return None  # the shop records no time of day
    lo, hi = _SHIFTS[m[1]]
    return (lambda v: v["hour"].between(lo, hi)), m.end()


def _rx_filter(sales: Sales, m):
    neg = bool(m[1] or m[2] or m[3])  # 'không kê đơn', 'trừ thuốc kê đơn ra ... còn lại', 'không cần đơn bác sĩ'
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
    """[(start, end, mask_fn, kind, shift name)] in question order, or None when a filter is visible but cannot be resolved exactly."""
    found = []
    for kind, rx, make in (("shift", _SHIFT_Q, lambda m: _shift_filter(sales, m)),
                           ("channel", _CHANNEL_Q, lambda m: _channel_filter(sales, m)),
                           ("staff", _STAFF_Q, lambda m: _staff_filter(sales, m)),
                           ("payment", _PAY_Q, lambda m: _payment_filter(sales, m)),
                           ("customer", _CUST_Q, lambda m: _attr_filter(sales, m, ("customer_id", "customer"))),
                           ("rx", _RX_Q, lambda m: _rx_filter(sales, m)),
                           ("ingredient", _INGR_Q, lambda m: _attr_filter(sales, m, ("code", "product"), r"hoat chat|thanh phan")),
                           ("group", _GROUP_Q, lambda m: _attr_filter(sales, m, ("code", "product"), r"nhom|loai|danh muc"))):
        for m in rx.finditer(s):
            if any(m.start() < f[1] and m.end() > f[0] for f in found):
                continue
            r = make(m)
            if r is None:
                return None
            found.append((m.start(), r[1], r[0], kind, m[1] if kind == "shift" else None))
    sf = _staff_name_filter(sales, s, [f[:2] for f in found]) if not any(f[3] == "staff" for f in found) else None
    if sf:
        found.append((sf[1], sf[2], sf[0], "staff", None))
    pf = _product_filter(sales, s, [f[:2] for f in found])
    if pf:
        found.append((pf[1], pf[2], pf[0], "product", None))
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
    shift_cmp = [f[3] for f in fs] == ["shift", "shift"]
    if len(ps) != 1 or ps[0][0] is None or (_GROWTH.search(rest) and not shift_cmp) or _CANCELLED.search(rest):
        return None
    a, b = ps[0]
    v = sales.valid(a, b)
    if v.empty:
        return None
    masks = [f[2](v).to_numpy(dtype=bool) for f in fs]
    money = [int(_half_up(v.loc[mk, "amount"].sum())) for mk in masks]
    kinds = [f[3] for f in fs]
    if kinds == ["shift", "shift"] and _PCT.search(rest) and re.search(r"\b(chenh|so voi|so|hon|tang|giam)\b", rest):
        # rulebook: compare the afternoon shift with the morning one, the morning shift is the base
        by = "order" if re.search(r"\bso don\b|\bbill\b", rest) else "amount"
        val = {f[4]: (v.loc[mk, "order"].nunique() if by == "order" else v.loc[mk, "amount"].sum()) for f, mk in zip(fs, masks)}
        if not val.get("sang") or "chieu" not in val:
            return None
        return {"type": "percent", "answer": _half_up((val["chieu"] - val["sang"]) / val["sang"] * 100, 2)}
    if len(fs) > 1:  # 'doanh thu đơn COD và đơn ví điện tử': one figure per filter, in question order
        same_kind = len(set(kinds)) == 1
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


# ---- several months, customers, thresholds, quantities in a unit ----
_MORE_VOCAB = _FILTER_VOCAB | set("""luon lien tuc sau ghi ba hai bon khach ai nguoi nao mua chi tieu lan it nhat tro len tren
xuat hien mat o bill moi tinh theo khac nhau cao thap dan tung lon hon khong nhau tiep ket thuc cu xet thoi gian""".split())
_MONTHS_ENDING = re.compile(r"\b(\d+|ba|hai|bon|sau) thang (?:lien (?:nhau|tiep) )?ket thuc (?:o |vao |tai )?thang (\d{1,2})"
                            r"(?:/| nam )(\d{4})\b")
_WORD_NUM = {"hai": 2, "ba": 3, "bon": 4, "sau": 6}
_MONTH_AT = re.compile(r"\b(?:thang )?(\d{1,2})(?:/| nam )(\d{4})\b")
_MONTH_RANGE = re.compile(r"\btu thang (\d{1,2})(?:/| nam )(\d{4}) (?:toi|den) (?:het )?thang (\d{1,2})(?:/| nam )(\d{4})\b")
_THRESHOLD = r"(?:it nhat|tu|tren|>=|≥|>)\s*"
_NUM = r"(\d[\d.,]*\s*(?:trieu|tr|k|nghin|ngan|d|dong)?)"


def _raw(q: str) -> str:
    return re.sub(r"\s+", " ", telex_fold(normalize_question(q))).strip()


def _rest_ok(s: str, *patterns: str) -> bool:
    for p in patterns:
        s = re.sub(p, " ", s)
    return _understood(s, _MORE_VOCAB)


def _one_period(q, s, as_of):
    ps = list(dict.fromkeys(p for _, p in _periods(q, s, as_of)))
    return ps[0] if len(ps) == 1 and ps[0][0] is not None else None


def _months(s: str) -> list[tuple[int, int]]:
    m = _MONTHS_ENDING.search(s)
    if m:  # '3 tháng liền nhau kết thúc ở tháng 5/2026'
        n, y, mo = _WORD_NUM.get(m[1]) or int(m[1]), int(m[3]), int(m[2])
        out = []
        for _ in range(min(n, 24)):
            out.insert(0, (y, mo))
            y, mo = (y - 1, 12) if mo == 1 else (y, mo - 1)
        return out
    m = _MONTH_RANGE.search(s)
    if m:
        y, mo, y2, mo2 = int(m[2]), int(m[1]), int(m[4]), int(m[3])
        out = []
        while (y, mo) <= (y2, mo2) and len(out) < 24:
            out.append((y, mo))
            y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
        return out
    return list(dict.fromkeys((int(y), int(mo)) for mo, y in _MONTH_AT.findall(s) if 1 <= int(mo) <= 12))


def _route_months(s: str, sales: Sales) -> dict | None:
    """Revenue over several named months: one figure each, the best/worst month, or 'kept rising'."""
    ms = _months(s)
    if len(ms) < 2 or not _REVENUE.search(s):
        return None
    if not _rest_ok(s, _MONTHS_ENDING.pattern, r"\b(\d+|ba|hai|bon) (?=thang\b)", _MONTH_RANGE.pattern, _MONTH_AT.pattern,
                    r"\bghi \d+ so\b", r"\b(\d+|ba|hai|bon) thang\b", r"\bthang (nao|truoc|trc|sau|cu|moi)\b",
                    r"\b(lien tiep|lien nhau)\b"):
        return None
    if re.search(r"\b(co|khong)\b", s) and not re.search(r"\b(lien tuc|luon|dan)\b", s):
        return None  # 'có ... không' only for the rising/falling question
    pers = [P.month(y, m) for y, m in ms]
    if any(not sales.order_count(*p) for p in pers):
        return None  # a month without sales: outside the data, the unanswerable rules decide
    rev = [sales.revenue(*p) for p in pers]
    if re.search(r"\bthang nao\b", s) and re.search(r"\b(cao|nhieu|lon) nhat\b", s):
        i = max(range(len(rev)), key=lambda i: (rev[i], -i))
        return {"type": "date", "answer": f"{ms[i][0]}-{ms[i][1]:02d}"}
    if re.search(r"\bthang nao\b", s) and re.search(r"\b(thap|it) nhat\b", s):
        i = min(range(len(rev)), key=lambda i: (rev[i], i))
        return {"type": "date", "answer": f"{ms[i][0]}-{ms[i][1]:02d}"}
    if re.search(r"\btang lien tuc\b|\bluon cao hon\b|\btang dan\b", s):
        return {"type": "boolean", "answer": all(a < b for a, b in zip(rev, rev[1:]))}
    if re.search(r"\bgiam lien tuc\b|\bluon thap hon\b|\bgiam dan\b", s):
        return {"type": "boolean", "answer": all(a > b for a, b in zip(rev, rev[1:]))}
    if re.search(r"\b(moi thang|tung thang|lan luot|theo thu tu|thu tu thoi gian|liet ke)\b", s) and not _PCT.search(s):
        return {"type": "list", "answer": rev}
    return None


def _top_k(s: str) -> tuple[int, bool]:
    m = re.search(r"\btop (\d{1,2})\b|(?<![/\d])\b(\d{1,2}) khach\b|\bliet ke (\d{1,2})\b", s)  # not '6/2025 khách'
    return (int(next(g for g in m.groups() if g)), True) if m else (1, False)


def _ranked(counts: pd.Series, k: int) -> list:
    """Highest first; ties by key ascending (rulebook §9)."""
    df = counts.rename("v").reset_index()
    return df.sort_values(["v", df.columns[0]], ascending=[False, True]).iloc[:k, 0].tolist()


def _route_customers(q: str, s: str, raw: str, as_of: date, sales: Sales) -> dict | None:
    if not re.search(r"\bkhach\b", s) or not sales.df["customer"].notna().any():
        return None
    per = _one_period(q, s, as_of)
    if per is None:
        return None
    v = sales.valid(*per)
    v = v[v["customer"].notna()]  # walk-in buyers are no customer (§1)
    if v.empty:
        return None
    k, listed = _top_k(s)
    glue = (r"\btop \d+\b", r"(?<![/\d])\b\d{1,2} khach\b", r"\bliet ke \d+\b", r"\bkhach hang\b", r"\b(ai|nao|la ai)\b",
            r"\bco tong tien mua cao nhat\b")
    names = v.groupby("customer_id")["customer"].agg(lambda x: x.mode().iloc[0])
    if re.search(r"\bmua (nhieu|nhiu) (lan|don|don hang) nhat\b|\bso don( mua)? (nhieu|nhiu) nhat\b|\bnhieu don nhat\b", s) \
            and _rest_ok(s, *glue, r"\btinh theo so don\b", r"\bco so don\b"):
        top = [names[c] for c in _ranked(v.groupby("customer_id")["order"].nunique(), k)]
    elif re.search(r"\b(chi tieu|chi|mua) (nhieu|nhiu) (tien )?nhat\b|\btong tien mua cao nhat\b", s) and _rest_ok(s, *glue):
        top = [names[c] for c in _ranked(v.groupby("customer_id")["amount"].sum(), k)]
    else:
        m = re.search(rf"\bmua {_THRESHOLD}(\d+) (?:don|lan)", raw)
        if not m or not _rest_ok(s, r"\b(da )?mua ((it nhat|tu|tren) )?\d+ (don|lan)( tro len| khac nhau)?\b",
                                 r"\bso khach( hang)?( da mua( hang)?)?\b", r"\bkhach( hang)?\b"):
            return None
        n = int(m[1]) + (1 if re.search(r"(tren|>)\s*\d", m[0]) and not re.search("tro len", raw) else 0)
        orders = v.groupby("customer_id")["order"].nunique()
        hit = int((orders >= n).sum())
        if _PCT.search(s):
            return {"type": "percent", "answer": _half_up(hit / len(orders) * 100, 2)}
        return {"type": "number", "answer": hit}
    if len(top) < k:
        return None
    return {"type": "list", "answer": top} if listed or k > 1 else {"type": "string", "answer": top[0]}


def _route_thresholds(q: str, s: str, raw: str, as_of: date, sales: Sales) -> dict | None:
    from datamate.cleaners import parse_number
    per = _one_period(q, s, as_of)
    if per is None:
        return None
    v = sales.valid(*per)
    if v.empty:
        return None
    m = re.search(rf"(?:mat hang|sp|san pham)\b.*?(?:o|trong|co mat o|co mat trong|xuat hien trong|xuat hien o) "
                  rf"{_THRESHOLD}?(\d+) (?:don|bill)", raw)
    if m and _rest_ok(s, r"\b(mat hang|sp|san pham)\b.*\b(don|bill)( hang)?( khac nhau)?( tro len)?\b"):
        n = int(m[1])
        items = sales.items(v)
        key = items["code"].map(_fold).str.replace(" ", "")  # spellings of one item count together
        return {"type": "number", "answer": int((items.groupby(key)["order"].nunique() >= n).sum())}
    m = re.search(rf"\b(don|ngay)\b.*?(?:doanh thu|tien hang|gia tri|ban (?:duoc|dc))(?: ca ngay| cua don)?(?: dat)? "
                  rf"{_THRESHOLD}?{_NUM}", raw)
    if m and _rest_ok(s, r"\b(don|ngay)\b.*\b(doanh thu|tien hang|gia tri|ban (duoc|dc))\b.*$"):
        x = parse_number(m[2].replace(" ", ""))
        if x is None or not re.search(r"(tro len|>=|≥|it nhat|tu)", m[0] + raw[m.end():m.end() + 12]):
            return None
        key = "order" if m[1] == "don" else "day"
        tot = v.groupby(key)["amount"].sum()
        return {"type": "number", "answer": int((tot >= x).sum())}
    return None


def _route_units(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """'bán được bao nhiêu kg Nếp cái': base-unit quantity, only when the asked unit is the item's base unit."""
    if not sales.has_lines:
        return None
    bases = {p: _fold(u) for p, u in sales.base_units().items()}  # from the lines, or the catalog when they have no unit
    if not bases:
        return None
    units = set(bases.values())
    m = re.search(r"\b(?:bao nhieu|may|so) (\w+)\b", s)
    if not m or m[1] not in units:
        return None
    unit = m[1]
    per = _one_period(q, s, as_of)
    if per is None:
        return None
    pf = _product_filter(sales, s, [m.span()])
    if pf:
        if not _rest_ok(s[:pf[1]] + " " + s[pf[2]:], rf"\b(bao nhieu|may|so) {unit}\b", r"\bmat hang\b"):
            return None
        v = sales.valid(*per)
        sold = v[pf[0](v).to_numpy(dtype=bool)]
        prods = set(sold["product"])
        if not prods or any(bases.get(p) != unit for p in prods):
            return None
        q_ = sold["base_qty"].sum()
        return {"type": "number", "answer": int(q_) if float(q_).is_integer() else float(q_)}
    size = re.search(r"\bsize (s|m|l|xl)\b", s)
    if _rest_ok(s, rf"\b(bao nhieu|may|so) {unit}\b", rf"\btheo {unit}\b", r"\bsize (s|m|l|xl)\b",
                r"\b(cong|tinh) (moi|tat ca|cac|tat ca cac) (mat hang|mon|loai do uong|loai)\b", r"\b(quan|mon)\b"):
        v = sales.items(sales.valid(*per))  # rulebook: every item whose base unit is <unit>, big units included
        if any(p not in bases for p in set(v["product"])):
            return None  # an item whose base unit we do not know could belong to the sum
        keep = v["product"].map(bases) == unit
        if size:  # 'ly size M': items named '... (M)'
            keep &= v["product"].map(lambda p: _fold(p).endswith(" " + size[1]))
        q_ = v.loc[keep, "base_qty"].sum()
        return {"type": "number", "answer": int(q_) if float(q_).is_integer() else float(q_)}
    return None


_DEBT = re.compile(r"\bno\b|cong no|mua chiu|con thieu|tuoi no")
_DEBT_VOCAB = _MORE_VOCAB | set("""no cong thieu tinh het chua tra bot thu hoi duoc chiu ghi them kem dang qua hon tuoi nhom
ngay khoan ma dat loi hai thu tu sau truoc cua hang voi bang ra""".split())


def _debt_rest_ok(s: str, *patterns: str) -> bool:
    for p in patterns:
        s = re.sub(p, " ", s)
    return _understood(s, _DEBT_VOCAB)


def _money_int(x: float) -> int:
    return int(_half_up(x))


def _route_debt(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §4: debt left at the end of a day, its age, debtors, credit added and debt collected in a period."""
    if not _DEBT.search(s):
        return None
    d = sales.debt
    if d is None:
        return None
    ps = list(dict.fromkeys(p for _, p in _periods(q, s, as_of)))
    flows = [p for p in ps if p[0] is not None]
    points = [p[1] for p in ps if p[0] is None]
    names = {}
    for cid, nm in d.o[["customer_id", "customer"]].dropna().drop_duplicates().itertuples(index=False):
        names.setdefault(_fold(nm), set()).add(cid)
    who = max((n for n in names if len(n) >= 5 and re.search(rf"\b{re.escape(n)}\b", s)), key=len, default=None)
    if who and len(flows) == 1 and re.search(r"\b(no|mua chiu|ghi no) them\b", s) and re.search(r"\btra\b", s):
        if len(names[who]) != 1 or not _debt_rest_ok(s, rf"\b{re.escape(who)}\b", r"\bkhach( hang)?\b"):
            return None  # two customers share the name: ambiguous
        cid = next(iter(names[who]))
        a, b = flows[0]
        return {"type": "list", "answer": [_money_int(d.added(a, b, cid)), _money_int(d.collected(a, b, cid))]}
    if who:
        return None
    if len(flows) == 1 and not points and re.search(r"\b(tra|thu) (bot )?no\b|\bthu hoi\b.*\bcong no\b", s) \
            and _debt_rest_ok(s):
        return {"type": "number", "answer": _money_int(d.collected(*flows[0]))}
    if flows or len(points) != 1 or not _debt_rest_ok(s, r"\b\d+\s*\d*\s*ngay\b", r"\b\d+\b"):
        return None
    x = points[0]
    if re.search(r"\btuoi no\b", s) and re.search(r"\b0\b.*\b7\b.*\b8\b.*\b15\b.*\btren 15\b", s):
        return {"type": "list", "answer": [_money_int(v) for v in d.aging(x)]}
    m = re.search(r"\b(qua|hon|tren) (\d+) ngay\b", s)
    if m and re.search(r"\bcon no\b|\bkhoan no\b|\bchua tra\b", s):
        return {"type": "number", "answer": _money_int(d.total_owed(x, min_age=int(m[2])))}
    if re.search(r"\b(bao nhieu|may|so) khach( hang)? ((dang|con|van) )+(no|cong no|thieu|chua tra)\b", s):
        return {"type": "number", "answer": int((d.by_customer(x) > 0).sum())}
    if re.search(r"\b(no|cong no) (nhieu|lon|cao) nhat\b", s):
        k, _ = _top_k(s)
        per = d.by_customer(x)
        top = per.rename("v").reset_index().sort_values(["v", per.index.name or "index"], ascending=[False, True]).head(k)
        nm = d.o.dropna(subset=["customer_id"]).groupby("customer_id")["customer"].agg(lambda v: v.mode().iloc[0])
        rows = [[nm[c], _money_int(v)] for c, v in zip(top.iloc[:, 0], top["v"])]
        return {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": rows}} if len(rows) == k else None
    if re.search(r"\bcon no\b|\bcon thieu\b|\bcong no\b", s):
        return {"type": "number", "answer": _money_int(d.total_owed(x))}
    return None


_OTHER_FILTERS = re.compile(r"\b(khach|nhan vien|ca sang|ca chieu|kenh|nhom|tra bang)\b")


def _price_change_day(sales: Sales, product: str, raw: str) -> date | None:
    """Day the item's price rose to the price the question names, from the shop's price history table."""
    from datamate.cleaners import parse_number
    m = re.search(r"\blen (?:gia )?(\d[\d.,]*\s*(?:d|dong|k)?)", raw)
    new = parse_number(m[1].replace(" ", "")) if m else None
    if new is None:
        return None
    for t in sales._tables.values():
        cols = {_colfold(c): c for c in t.columns}
        when = next((cols[c] for c in cols if re.search(r"ngay ap dung", c)), None)
        price = next((cols[c] for c in cols if re.search(r"gia moi|gia ban le", c)), None)
        if not when or not price:
            continue
        prod = next((c for c in t.columns if c not in (when, price) and Sales.match(t[c].astype(str), product).any()), None)
        if prod is None:
            return None
        h = t[Sales.match(t[prod].astype(str), product)].sort_values(when)
        prev = None
        for d, p in zip(pd.to_datetime(h[when], errors="coerce"), pd.to_numeric(h[price], errors="coerce")):
            if p == new and (prev is None or p > prev) and pd.notna(d):
                return d.date()  # the first rise to that price
            prev = p
    return None


def _route_prices(q: str, s: str, raw: str, as_of: date, sales: Sales) -> dict | None:
    """Unit price of an item on a day; quantity sold N days from a price rise vs the N days before (rulebook)."""
    if not sales.has_lines or _OTHER_FILTERS.search(s) or not re.search(r"\bgia\b", s):
        return None
    pf = _product_filter(sales, s, [])
    if not pf:
        return None
    name = sales.df.loc[pf[0](sales.df).to_numpy(dtype=bool), "product"]
    if name.nunique() != 1:
        return None
    name = name.iloc[0]
    bases = {p: _fold(u) for p, u in sales.base_units().items()}
    days = list(dict.fromkeys(p[0] for _, p in _periods(q, s, as_of) if p[0] is not None and p[0] == p[1]))
    n = re.search(r"\b(\d+) ngay ke tu\b", s)
    if re.search(r"\b(tang gia|len gia|doi gia)\b", s) and n and _PCT.search(s):
        unit = re.search(r"\b(?:tinh theo|so|luong ban tinh theo) (\w+)\b", s)
        if unit and unit[1] in set(bases.values()) and bases.get(name) != unit[1]:
            return None  # counted in another unit than the item's base unit
        d = days[0] if len(days) == 1 else (_price_change_day(sales, name, raw) if not days else None)
        if d is None:
            return None
        k = int(n[1])
        from datetime import timedelta
        after = sales.qty(d, d + timedelta(days=k - 1), product=name)
        before = sales.qty(d - timedelta(days=k), d - timedelta(days=1), product=name)
        return {"type": "percent", "answer": _half_up((after - before) / before * 100, 2)} if before else None
    unit = re.search(r"\b(?:mot|1) (\w+)\b", s)
    if re.search(r"\b(don gia|gia ban|gia)\b", s) and len(days) == 1 and unit and not _PCT.search(s) \
            and not re.search(r"\b(tang|len|doi|giam|von|nhap)\b", s):
        if bases.get(name) not in (None, unit[1]):
            return None
        v = sales.unit_price(days[0], name)
        return None if v is None else {"type": "number", "answer": int(v) if float(v).is_integer() else v}
    return None


_IMPORT_VOCAB = _MORE_VOCAB | set("nhap phieu gia binh quan bo ra het vao nha cung cap ncc tri".split())


def _route_imports(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §5: money spent on purchases in a period, average purchase price of an item, top supplier."""
    if not re.search(r"\bnhap\b", s) or _OTHER_FILTERS.search(s.replace("nha cung cap", "")):
        return None
    im = sales.imports
    per = _one_period(q, s, as_of)
    if im is None or per is None:
        return None
    if re.search(r"\bgia nhap binh quan\b|\bnhap vao gia binh quan\b|\bnhap\b.*\bbinh quan\b.*\btien mot\b", s):
        pf = _product_filter(sales, s, [])
        unit = re.search(r"\b(?:mot|1) (\w+(?: \w+)?)\b", s)
        if not pf or not unit:
            return None
        name = sales.df.loc[pf[0](sales.df).to_numpy(dtype=bool), "product"].unique()
        rest = s[:pf[1]] + " " + s[pf[2]:]
        for u in (unit[1], unit[1].split()[0]):  # 'xe 4m3' or 'hộp'
            if len(name) == 1 and _understood(re.sub(rf"\b(?:mot|1) {re.escape(u)}\b", " ", rest), _IMPORT_VOCAB | {"cua"}):
                v = im.avg_price(*per, name[0], u)
                if v is not None:
                    return {"type": "number", "answer": _money_int(v)}
        return None
    if re.search(r"\bnha cung cap\b|\bncc\b", s):
        if not (re.search(r"\b(nha cung cap|ncc) nao\b", s) and re.search(r"\b(cao|nhieu|lon) (tien )?(hang )?nhat\b", s)
                and _understood(s, _IMPORT_VOCAB | {"duoc", "tu"})):
            return None
        top = im.top_supplier(*per)
        return {"type": "string", "answer": top} if top else None
    if re.search(r"\btien\b|\bgia tri\b", s) and re.search(r"\bnhap( hang| vao)?\b|\bphieu nhap\b", s) \
            and _understood(s.replace("gia tri", " "), _IMPORT_VOCAB):
        return {"type": "number", "answer": _money_int(im.spent(*per))}
    return None


_TOP_STAFF = re.compile(r"\bnhan vien (ban )?gioi nhat\b|\b(nhan vien|nguoi ban) nao (co )?(doanh thu|ban duoc nhieu tien"
                        r"|ban nhieu tien)( cao)? nhat\b|\b(ai la )?(nguoi ban|nhan vien) (co )?doanh thu cao nhat\b")


def _route_staff(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §3: best seller among staff = highest revenue (§1) in the period; ties by code."""
    if not _TOP_STAFF.search(s) or not sales.df["staff"].notna().any():
        return None
    if not _understood(_TOP_STAFF.sub(" ", s), _MORE_VOCAB | {"gioi"}):
        return None
    per = _one_period(q, s, as_of)
    if per is None:
        return None
    v = sales.valid(*per)
    v = v[v["staff"].notna()]
    if v.empty:
        return None
    top = _ranked(v.groupby(v["staff"].astype(str))["amount"].sum(), 1)
    return {"type": "string", "answer": top[0]}


_DELIVERY_Q = re.compile(r"\b(dot giao( hang)?|dot hang|lan giao|chuyen hang|chuyen giao)\b")


def _delivery_batches(sales: Sales) -> pd.DataFrame | None:
    """(order, batch, day) rows of the shop's delivery log: a table with an order id, a delivery date and a batch no."""
    ids = set(sales.df["order"].unique())
    for name, t in sales._tables.items():
        if not re.search(r"giao|cho hang|van chuyen", _colfold(name)):
            continue
        cols = {_colfold(c): c for c in t.columns}
        when = next((cols[c] for c in cols if re.search(r"(ngay|thoi gian|thoi diem) (giao|cho)", c)), None)
        batch = next((cols[c] for c in cols if re.search(r"lan giao|luot giao|dot giao|^dot$|^lan$|^luot$", c)), None)
        key = next((c for c in t.columns if c != "_source" and t[c].astype(str).str.strip().isin(ids).mean() >= 0.9), None)
        if when and batch and key:
            return pd.DataFrame({"order": t[key].astype(str).str.strip(), "batch": t[batch].astype(str),
                                 "day": pd.to_datetime(t[when], errors="coerce").dt.date}).dropna(subset=["day"])
    return None


def _route_deliveries(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook: deliveries in month X = (order, batch) pairs delivered in X, returned orders included."""
    if not _DELIVERY_Q.search(s) or re.search(r"\b(huy|tre|tra)\b", s):
        return None
    rest = _DELIVERY_Q.sub(" ", s)
    if not _understood(rest, _MORE_VOCAB | {"xe", "cho", "giao", "da", "khach", "cua", "dem"}):
        return None
    per = _one_period(q, s, as_of)
    d = _delivery_batches(sales) if per else None
    if d is None:
        return None
    a, b = per
    d = d[(d["day"] >= a) & (d["day"] <= min(b, as_of))]
    return {"type": "number", "answer": int(d.drop_duplicates(["order", "batch"]).shape[0])}


_UNSOLD_Q = re.compile(r"\b(mat hang|hang|mon|sp|san pham)( bi)? e( han)?\b|\b(khong|ko|k|hong) (ban|ai mua)( ra)?( duoc| dc)?"
                       r"( duoc)? (cai|mon|chiec)( nao)?\b|\bban (ra )?(khong|ko|k|hong) (duoc|dc) (cai|mon|chiec) nao\b")
_SPAN = re.compile(r"\btu (?:ngay )?(\d{1,2})/(\d{1,2})/(\d{4}) (?:den|toi) (?:het )?(?:ngay )?(\d{1,2})/(\d{1,2})/(\d{4})\b")


def _route_unsold(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §5: items sold before the period (orders of §1) with no such order in the period."""
    if not _UNSOLD_Q.search(s) or not sales.has_lines or not re.search(r"\b(bao nhieu|may|so|dem)\b", s):
        return None
    m = _SPAN.search(s)
    if m:
        a, b = date(int(m[3]), int(m[2]), int(m[1])), date(int(m[6]), int(m[5]), int(m[4]))
        rest = _SPAN.sub(" ", s)
    else:
        per = _one_period(q, s, as_of)
        if per is None:
            return None
        (a, b), rest = per, s
    rest = re.sub(r"\bgiai doan\b|\bden muc\b|\bvan dang ban\b|\bhan\b", " ", _UNSOLD_Q.sub(" ", rest))
    if not _understood(rest, _MORE_VOCAB | {"bi", "dem", "trong", "nao", "ai", "mua", "ma", "total", "ra"}):
        return None
    v = sales.items(sales.valid(None, b))
    key = v["code"].map(_fold).str.replace(" ", "")
    before = set(key[v["day"] < a])
    during = set(key[v["day"] >= a])
    return {"type": "number", "answer": len(before - during)}


_PROFIT_VOCAB = _MORE_VOCAB | set("lai loi gop rong nhuan tru het chi phi con mang lon ca tong nao".split())


def _route_profit(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §5: gross profit (revenue - qty x line cost), the most profitable item, monthly net profit."""
    net = re.search(r"\b(lai|loi) rong\b|\bloi nhuan rong\b|\btru (het )?chi phi\b", s)
    gross = re.search(r"\b(lai|loi) gop\b|\bloi nhuan gop\b|\b(lai|loi) nhat\b", s)
    if not (net or gross) or not _understood(s, _PROFIT_VOCAB) or _OTHER_FILTERS.search(s):
        return None
    per = _one_period(q, s, as_of)
    if per is None or not sales.order_count(*per):
        return None
    if re.search(r"\b(hang|mat hang|san pham|sp|mon) nao\b|\bla gi\b", s):
        g = sales.gross_profit(*per, by_product=True)
        if g is None or g.empty:
            return None
        return {"type": "string", "answer": _ranked(g, 1)[0]}
    g = sales.gross_profit(*per)
    if g is None:
        return None
    if net:
        x = sales.expenses(*per)
        return None if x is None else {"type": "number", "answer": _money_int(g - x)}
    return {"type": "number", "answer": _money_int(g)}


_STOCK_Q = re.compile(r"\bton\b|\btrong kho\b|\bcon lai\b|\bcon ton\b")
_STOCK_VOCAB = _MORE_VOCAB | set("ton kho trong con lai cuoi het chan le luc dang gia von tri hang".split())


def _route_stock(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §5: stock left at the end of today, in base units or [big units, base units]; stock value at cost."""
    if not _STOCK_Q.search(s) or re.search(r"\b(no|nhap|ban duoc|doanh thu)\b", s):
        return None
    st = sales.stock
    if st is None:
        return None
    ps = list(dict.fromkeys(p for _, p in _periods(q, s, as_of)))
    if len(ps) != 1 or ps[0][1] != as_of and ps[0][0] is not None:
        return None
    x = ps[0][1]
    if re.search(r"\bgia tri\b|\bdang bao nhieu tien\b", s) and re.search(r"\bgia von\b", s):
        if not _understood(s, _STOCK_VOCAB | {"so", "tinh", "theo", "tien"}):
            return None
        v = st.value(x)
        return None if v is None else {"type": "number", "answer": _money_int(v)}
    pf = _product_filter(sales, s, [])
    if not pf:
        return None
    names = sales.df.loc[pf[0](sales.df).to_numpy(dtype=bool), "product"].unique()
    if len(names) != 1:
        return None
    name = names[0]
    rest = s[:pf[1]] + " " + s[pf[2]:]
    left = st.left_at(name, x)
    base = _fold(sales.base_units().get(name, "")) or st.base.get(name, "")  # the stock list is in base units
    if left is None or not base:
        return None
    m = re.search(r"\b(\w+) chan\b.*\ble\b.*?\b(\w+)\b|\b(\w+) chan\b.*\b(\w+) le\b", rest)
    if m:
        big, small = (m[1], m[2]) if m[1] else (m[3], m[4])
        f = {_fold(u): r for u, r in st.units(name).items()}.get(big)
        if small != base or not f or f <= 1:
            return None
        return {"type": "list", "answer": [int(left // f), int(round(left - (left // f) * f))]}
    u = re.search(r"\b(?:bao nhieu|may|so) (\w+)\b|\bla bao nhieu (\w+)\b", rest)
    unit = (u[1] or u[2]) if u else None
    if unit != base or not _understood(re.sub(rf"\b{unit}\b", " ", rest), _STOCK_VOCAB | {"vay", "tinh", "den"}):
        return None
    return {"type": "number", "answer": int(left) if float(left).is_integer() else left}


_EXPIRY_Q = re.compile(r"\bhet han\b|\bhan dung\b|\bhan su dung\b|\bhsd\b")
_ON_DAY = re.compile(r"\b(?:theo ton kho|tinh den het|den het|den cuoi|cuoi) ngay (\d{1,2})/(\d{1,2})/(\d{4})\b")


def _route_lots(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §5: lots left on day D and their expiry: the nearest-expiry lot of an item, lots / items / the capital
    in lots expiring in a window, items listed by their earliest expiry (then code)."""
    if not _EXPIRY_Q.search(s):
        return None
    lots = sales.lots
    if lots is None:
        return None
    m = _ON_DAY.search(s)
    d = date(int(m[3]), int(m[2]), int(m[1])) if m else as_of
    left = lots.left(d)
    live = left[(left["left"] > 0) & (left["expiry"] >= d)]  # still in stock and not yet expired on day D
    if re.search(r"\bgan het han nhat\b", s):
        pf = _product_filter(sales, s, [m.span()] if m else [])
        if not pf:
            return None
        codes = set(sales.df.loc[pf[0](sales.df).to_numpy(dtype=bool), "code"].astype(str).str.strip())
        x = live.loc[live["item"].isin(codes), "expiry"].min()
        return {"type": "date", "answer": x.isoformat()} if pd.notna(x) else None
    m2 = _SPAN.search(s)
    if m2:
        a, e = date(int(m2[3]), int(m2[2]), int(m2[1])), date(int(m2[6]), int(m2[5]), int(m2[4]))
    elif (m3 := re.search(r"\btu (?:nay|hom nay) den (?:het )?(?:ngay )?(\d{1,2})/(\d{1,2})/(\d{4})\b", s)):
        a, e = d, date(int(m3[3]), int(m3[2]), int(m3[1]))
    elif (m4 := re.search(r"\btrong (\d+) ngay toi\b", s)):
        a, e = d, d + timedelta(days=int(m4[1]))
    else:
        return None
    span = live[(live["expiry"] >= a) & (live["expiry"] <= e)]
    if re.search(r"\btien von\b", s):
        if lots.cost is None:
            return None
        return {"type": "number", "answer": _money_int(float((span["left"] * lots.cost.reindex(span.index)).sum()))}
    if re.search(r"\b(may|bao nhieu|so) lo\b", s):
        return {"type": "number", "answer": int(len(span))}
    if re.search(r"\b(may|bao nhieu|so) (mat hang|san pham|sp|loai hang|thuoc)\b", s):
        return {"type": "number", "answer": int(span["item"].nunique())}
    if re.search(r"\b(hang|san pham|sp|mat hang|thuoc) nao\b|\bnhung (sp|san pham|mat hang|hang|thuoc)\b", s):
        first = span.groupby("item")["expiry"].min().reset_index().sort_values(["expiry", "item"])
        names = lots.names()
        return {"type": "list", "answer": [names.get(i, i) for i in first["item"]]} if len(first) else None
    return None


def _route_repair(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §6 'Sửa xe': visits / tickets (warranty included), visits doing a job (warranty excluded), vehicles by
    plate, busiest and hardest-working mechanic, warranty rate, average per paid ticket, regular vehicles, commission."""
    rep = sales.repair
    if rep is None:
        return None
    from datamate.repair import Repair, asked_job
    per = _one_period(q, s, as_of)
    if per is None:
        return None
    t = rep.tickets(*per, as_of)
    staff = sorted({x for x in sales.df["staff"].dropna().unique()}, key=len, reverse=True)
    who = next((x for x in staff if re.search(rf"\b{re.escape(_fold(x).split()[-1])}\b", s)), None)
    if who and re.search(r"\btho\b", s):
        t = t[t["staff"] == who]
    paid = t[~t["warranty"]]
    if re.search(r"\bhoa hong\b", s) and who:
        pct = None
        for name, tb in sales._tables.items():
            col = next((c for c in tb.columns if re.search(r"hoa hong", _colfold(c))), None)
            nm = next((c for c in tb.columns if re.fullmatch(r"ho ten|ten|ten tho|nhan vien", _colfold(c))), None)
            if col and nm:
                row = tb[tb[nm].astype(str).str.strip() == who]
                pct = pd.to_numeric(row[col], errors="coerce").iloc[0] if len(row) else None
        return {"type": "number", "answer": _money_int(float(t["amount"].sum()) * pct / 100)} if pct is not None else None
    if re.search(r"\b(ty|ti) le bao hanh\b", s):
        return {"type": "percent", "answer": _half_up(100 * t["warranty"].sum() / len(paid), 2)} if len(paid) else None
    if re.search(r"\btrung binh\b", s) and re.search(r"\b(phieu|luot)\b", s):
        return {"type": "number", "answer": _money_int(float(paid["amount"].sum()) / len(paid))} if len(paid) else None
    if re.search(r"\btho nao\b", s):
        if re.search(r"\bcham chi\b|nhieu ngay", s):  # §3: most working days, warranty tickets included
            v = t.groupby("staff")["day"].nunique()
        elif re.search(r"\bnhieu (luot|phieu|xe)\b|\blam nhieu nhat\b", s):
            v = t.groupby("staff").size()
        else:
            return None
        return {"type": "string", "answer": _ranked(v, 1)[0]} if len(v) else None
    if re.search(r"\bkhach quen\b|\b(toi|den) (tu )?(2|hai) lan\b|\btoi nhieu lan\b", s):
        n = paid.groupby("plate").size()
        reg = sorted(n[n >= 2].index)
        if re.search(r"\b(xe|bien so) nao\b", s):
            return {"type": "list", "answer": reg} if reg else None
        return {"type": "number", "answer": len(reg)} if re.search(r"\b(bao nhieu|may|so)\b", s) else None
    if re.search(r"\b(bao nhieu|may|so) (chiec xe|xe khac nhau|bien so)\b", s):
        return {"type": "number", "answer": int(t["plate"].nunique())}
    job = asked_job(s)
    if re.search(r"\b(bao nhieu|may|so) (luot|phieu|lan|xe)\b", s):
        if job:
            return {"type": "number", "answer": int(len(Repair.doing(t, job)))}
        return {"type": "number", "answer": int(len(t))}
    return None



_TRADE = re.compile(r"(?<!doanh )\bthu (lai )?may cu\b|\bthu (vao |ve )?(bao nhieu|bn|may) (may|chiec) cu\b|\bmay thu (cu|lai)\b|\btro gia\b|\bthu cu doi moi\b")


def _route_phone(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    """Rulebook §6 'Cửa hàng điện thoại': trade-ins, amount customers had to pay, installments (overdue, paid in),
    warranty visits and rate, phones sold, revenue / ranking by model line ('…GB' cut off), brand and kind."""
    ph = sales.phone
    if ph is None:
        return None
    from datamate.phone import model_line
    raw = q.lower()
    if re.search(r"\bqua han\b", s) and re.search(r"\bgop\b", s) and ph.plan is not None:
        ps = list(dict.fromkeys(p for _, p in _periods(q, s, as_of)))
        if any(p[0] is not None for p in ps) or len(ps) > 1:
            return None
        ov = ph.overdue(ps[0][1] if ps else as_of)
        if re.search(r"\b(bao nhieu|may|so) (don|hop dong|khoan)\b", s):
            return {"type": "number", "answer": int(len(ov))}
        if re.search(r"\b(bao nhieu|may|so) (khach|nguoi)\b", s):
            cust = sales.df.drop_duplicates("order").set_index("order")["customer_id"]
            return {"type": "number", "answer": int(cust.reindex(ov.index).nunique())}
        if re.search(r"\b(tien|bao nhieu)\b", s):
            return {"type": "number", "answer": _money_int(float(ov.sum()))}
        return None
    per = _one_period(q, s, as_of)
    if per is None:
        return None
    a, b = per
    b = min(b, as_of)
    if _TRADE.search(s):
        orders = ph.valid_orders(a, b).astype(str)
        if ph.trade is None:
            return None
        tr = ph.trade.reindex(orders).fillna(0)
        if re.search(r"\b(may|dong may) nao\b", s) and ph.trade_models is not None:
            m = ph.trade_models[ph.trade_models["order"].isin(set(orders))]["model"].dropna()
            v = (m.map(model_line) if re.search(r"\bdong may\b", s) else m).value_counts()
            return {"type": "string", "answer": _ranked(v, 1)[0]} if len(v) else None
        if re.search(r"\b(bao nhieu|bn|may|so) (may|chiec|lan|luot|don)\b|\bthu (vao |ve )?(bao nhieu|bn|may) (may|chiec)\b", s) \
                and not re.search(r"\btien\b", s):
            if ph.trade_models is not None:
                return {"type": "number", "answer": int(ph.trade_models["order"].isin(set(orders)).sum())}
            return {"type": "number", "answer": int((tr > 0).sum())}
        if re.search(r"\b(tien|bao nhieu|tong)\b", s):
            return {"type": "number", "answer": _money_int(float(tr.sum()))}
        return None
    if re.search(r"\bkhach (phai|can) tra\b", s) and ph.pay is not None and not re.search(r"\b(no|gop|tra lai)\b", s):
        orders = ph.valid_orders(a, b)
        return {"type": "number", "answer": _money_int(float(ph.pay.reindex(orders).fillna(0).sum()))}
    if re.search(r"\bbao hanh\b", s) and ph.warranty is not None:
        w = ph.warranty[(ph.warranty["day"] <= b) & ((ph.warranty["day"] >= a) if a else True)]
        if re.search(r"\b(ty|ti) le\b", s):
            sold = float(ph.phones(a, b)["qty"].sum())
            return {"type": "percent", "answer": _half_up(100 * len(w) / sold, 2)} if sold else None
        if re.search(r"\b(dong may|may) nao\b", s) and re.search(r"\bnhieu (nhat|lan nhat|luot nhat)\b", s):
            v = w["model"].dropna().value_counts()
            return {"type": "string", "answer": _ranked(v, 1)[0]} if len(v) else None
        if re.search(r"\b(bao nhieu|may|so) (luot|lan)\b", s):
            return {"type": "number", "answer": int(len(w))}
        if re.search(r"\b(bao nhieu|may|so) (may|chiec)\b", s):
            return {"type": "number", "answer": int(w["imei"].nunique())}
        return None
    if re.search(r"\bbao hanh\b", s) and ph.warranty is None or re.search(r"\b(tra gop|gop)\b", s) and ph.plan is None:
        return None  # the shop keeps no such book: not the sales lines' business
    if re.search(r"\b(tra gop|tien gop|da gop|gop duoc)\b", s):
        plan = ph.plan[~ph.plan.index.isin(ph._cancelled())]
        if re.search(r"\b(bao nhieu|may|so) don\b", s) and not re.search(r"\btien\b", s):
            ok = set(ph.valid_orders(a, b).astype(str))
            return {"type": "number", "answer": int(plan.index.isin(ok).sum())}
        if re.search(r"\b(tien gop|da gop|gop duoc|thu (duoc )?(bao nhieu )?(tien )?gop)\b", s):
            p = ph.paid[(ph.paid["day"] <= b) & ((ph.paid["day"] >= a) if a else True)]
            p = p[p["order"].isin(plan.index)].merge(plan[["buy"]], left_on="order", right_index=True)
            return {"type": "number", "answer": _money_int(float(p.loc[p["day"] > p["buy"], "amount"].sum()))}
        return None
    v = ph.phones(a, b)
    lines = sorted({_fold(x): x for x in ph.phones(None, as_of)["line"].dropna()}.items(), key=lambda kv: -len(kv[0]))
    brands = {_fold(x): x for x in ph.phones(None, as_of)["brand"].dropna()} | {"apple": "Apple"}
    ln = next((x for k, x in lines if re.search(rf"\b{re.escape(k)}\b(?! (pro|plus|max|ultra|mini|[a-z]?\d))", s)), None)
    br = next((x for k, x in brands.items() if re.search(rf"\b{re.escape(k)}\b", s)), None) if ln is None else None
    kind = ("used" if re.search(r"\bmay cu\b", s) else "new" if re.search(r"\bmay moi\b", s)
            else "accessory" if re.search(r"\bphu kien\b", s) else None)
    if kind == "accessory":
        allv = sales.valid(a, b)
        v = allv[ph.kind.reindex(allv.index).eq("accessory").to_numpy()]
    elif kind:
        v = v[v["kind"] == kind]
    if ln:
        v = v[v["line"] == ln]
    elif br:
        v = v[v["brand"] == br]
    asks_brand = "hãng" in raw or re.search(r"\bthuong hieu\b", s)
    if re.search(r"\b(dong may|dong dien thoai)\b", s) or asks_brand:
        if ln or br:
            return _phone_measure(s, v, sales, a, b)
        if not re.search(r"\b(nao|top \d+)\b", s) or kind == "accessory":
            return None
        key = "brand" if asks_brand and not re.search(r"\bdong may\b", s) else "line"
        by_money = re.search(r"\b(doanh thu|tien|doanh so)\b", s)
        if not (by_money or _BEST.search(s) or re.search(r"\bnhieu (may|nhat)\b", s)):
            return None
        vals = v.groupby(key)["amount" if by_money else "qty"].sum()
        k, many = _top_k(s)
        top = _ranked(vals[vals > 0], k)
        if len(top) < k:
            return None
        return {"type": "list", "answer": top} if many else {"type": "string", "answer": top[0]}
    if ln or br or kind:
        return _phone_measure(s, v, sales, a, b)
    if re.search(r"\b(bao nhieu|may|so) (may|chiec|dien thoai|chiec dien thoai|may dien thoai)\b", s) and \
            re.search(r"\bban\b", s) and not re.search(r"\b(tien|doanh thu)\b", s):
        return {"type": "number", "answer": int(v["qty"].sum())}
    return None


def _phone_measure(s: str, v: pd.DataFrame, sales: Sales, a, b) -> dict | None:
    """Revenue, share of shop revenue or phones sold of the lines kept (a model line, a brand, a kind)."""
    if re.search(r"\b(nao|top \d+|trung binh|tb|moi)\b", s):
        return None
    if _PCT.search(s) or _SHARE.search(s):
        if not _REVENUE.search(s):
            return None
        tot = sales.revenue(a, b)
        return {"type": "percent", "answer": _half_up(100 * float(v["amount"].sum()) / tot, 2)} if tot else None
    if _REVENUE.search(s):
        return {"type": "number", "answer": _money_int(float(v["amount"].sum()))}
    if re.search(r"\b(bao nhieu|may|so) (may|chiec|cai|san pham)\b", s) and re.search(r"\bban\b", s):
        return {"type": "number", "answer": int(v["qty"].sum())}
    return None


def route_more(q: str, s: str, as_of: date, sales: Sales) -> dict | None:
    raw = _raw(q)
    for f in ((lambda: _route_repair(q, s, as_of, sales)) if INDUSTRY_ROUTES else (lambda: None),
              lambda: _route_lots(q, s, as_of, sales),
              lambda: _route_debt(q, s, as_of, sales), lambda: _route_imports(q, s, as_of, sales),
              lambda: _route_staff(q, s, as_of, sales), lambda: _route_deliveries(q, s, as_of, sales),
              lambda: _route_unsold(q, s, as_of, sales), lambda: _route_profit(q, s, as_of, sales),
              lambda: _route_stock(q, s, as_of, sales),
              lambda: _route_prices(q, s, raw, as_of, sales),
              lambda: _route_months(s, sales),
              lambda: _route_customers(q, s, raw, as_of, sales),
              lambda: _route_thresholds(q, s, raw, as_of, sales), lambda: _route_units(q, s, as_of, sales)):
        try:
            r = f()
        except LookupError:  # the shop's data cannot answer this one (e.g. debt before the end of its data)
            return None
        if r is not None:
            return r
    return None
