"""Rulebook §4 (công nợ) over a shop's orders and payment receipts.

Found by code, not by the profile: the order total the customer owes (after order discount, incl. shipping) and a
receipts table (order id, time, amount). When the shop also records a 'remaining debt' column, the computed debt
at the end of the data must match it, or the shop gets no debt answers (a wrong reading costs every question).
"""
import re
from datetime import date

import pandas as pd

from datamate.cleaners import norm_key, parse_number

_TOTAL = ("tong sau giam gia", "phai thu", "tong don", "tong thanh toan", "tong bill", "tong tien", "tongtien", "tong")
_REMAIN = ("con no", "du no", "con phai thu", "chua tra", "con lai")
_METHOD = ("phuong thuc thanh toan", "hinh thuc thanh toan", "phuong thuc tt", "hinh thuc tt", "tra bang", "httt", "pttt")
_CHANNEL = ("kenh ban", "kenh ban hang", "kenh", "nguon don", "channel")
_MARKETPLACE = r"shopee|lazada|tiki|tiktok|sendo|san tmdt|thuong mai dien tu"
_AMOUNT = ("gia tri", "so tien thu", "so tien", "tien thu", "tien")
MATCH_MIN = 0.95


def _name(c) -> str:
    return norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ").strip()


def _pick(cols, names) -> str | None:
    by = {_name(c): c for c in cols}
    return next((by[n] for n in names if n in by), None)


def _is_time(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    head = s.dropna().astype(str).head(200)
    return len(head) > 0 and pd.to_datetime(head, errors="coerce", format="mixed").notna().mean() >= 0.9


_MONEY = r"(\d[\d.,]*\s*(?:tr\s*\d*|trieu|k|nghin|ngan|d|dong|vnd)?)"


def _note_left(v, total: float | None = None) -> float | None:
    """Still owed according to a debt note: 0 when paid off ('đã trả đủ', 'khách trả hết rồi') or no note; the
    amount after 'thiếu lại' / 'ghi sổ' / 'nợ'; the whole order for 'nợ cả đơn' / 'chưa trả'; the order minus what was
    paid for 'đưa trước X, còn lại ghi sổ'. None when the note says none of these (the caller gives up on debt)."""
    if v is None or (isinstance(v, float) and v != v) or not str(v).strip():
        return 0.0
    t = norm_key(v)
    money = lambda s: parse_number(s.replace(" ", ""))
    if re.search(r"\b(du|het|xong)\b", t):
        return 0.0
    m = re.search(rf"\b(?:con thieu|con no|con lai|thieu lai|thieu|ghi no|ghi so|no)\s+{_MONEY}", t)
    if m:
        return money(m[1])
    if total is not None and re.search(r"\bno ca don\b|\bchua tra\b|\bghi no ca\b", t):
        return float(total)
    m = re.search(rf"\b(?:dua truoc|tra truoc|tra|ck|dua)\s+{_MONEY}.*\b(?:con lai|con) (?:ghi so|ghi no|no)\b", t)
    if total is not None and m:
        return max(float(total) - money(m[1]), 0.0)
    return None


class Debt:
    def __init__(self, sales, debt_cats=("debt",)):
        self.s = sales
        p, tables = sales.p, sales._tables
        dc = p.get("debt_cols") or {}  # columns the README names in its conventions
        if p.get("orders"):
            ot, key = p["orders"]["table"], p["orders"]["order_id"]
        elif p["lines"].get("order_id"):  # order fields repeated on every line, or an order-level table only
            ot, key = p["lines"]["table"], p["lines"]["order_id"]
        else:
            raise ValueError("no order id")
        o = tables[ot].drop_duplicates(key)
        nums = [c for c in o.columns if pd.api.types.is_numeric_dtype(o[c])]
        total = dc["total"] if dc.get("total") in nums else _pick(nums, _TOTAL)
        remain = dc["remain"] if dc.get("remain") in nums else _pick(nums, _REMAIN)
        ids = o[key].astype(str).str.strip()
        left_at_end = None  # the shop's own 'still owed at the end of the data', when the README says it holds then
        if remain and dc.get("remain_at_end"):
            left_at_end = pd.to_numeric(o.set_index(ids)[remain], errors="coerce").fillna(0)
        elif dc.get("note") in o.columns and dc.get("remain_at_end"):
            tot = pd.to_numeric(o[total], errors="coerce") if total else pd.Series(None, index=o.index, dtype=float)
            left_at_end = pd.Series([_note_left(v, None if pd.isna(x) else x) for v, x in zip(o[dc["note"]], tot)],
                                    index=ids, dtype=object)
            if left_at_end.isna().any():  # a note we cannot read: no debt answers rather than wrong ones
                raise ValueError("unreadable debt note")
        self.end = None  # set when only the shop's 'remaining debt at the end of the data' can be used
        if total is None and left_at_end is None:
            raise ValueError("no order total column")
        df = sales.df.drop_duplicates("order").set_index("order")
        orders = pd.DataFrame({"total": pd.to_numeric(o[total], errors="coerce").fillna(0).to_numpy() if total else 0.0},
                              index=ids)
        for c in ("day", "status", "customer", "customer_id", "payment"):
            orders[c] = df[c].reindex(orders.index)
        if not orders["payment"].notna().any():  # profile left payment out: the order table's method column
            pm = _pick([c for c in o.columns if o[c].nunique() <= 20], _METHOD)
            if pm:
                orders["payment"] = o.set_index(ids)[pm].reindex(orders.index)
        ch = _pick([c for c in o.columns if o[c].nunique() <= 30], _CHANNEL)
        market = (o.set_index(ids)[ch].reindex(orders.index).map(lambda v: bool(pd.notna(v) and re.search(_MARKETPLACE,
                  norm_key(v)))) if ch else pd.Series(False, index=orders.index))
        try:
            self.pay = self._receipts(tables, set(orders.index), ot, dc.get("paid"))
        except ValueError:
            if left_at_end is None:
                raise
            # no payment history: the README's remaining-debt figure holds at the end of the data, and only then
            self.pay = pd.DataFrame(columns=["order", "day", "amount"])
            self.end = sales.df["day"].max()
            self.left = left_at_end
        from datamate.direct import _pay_cat  # payment classes shared with the router
        cats = orders["payment"].map(lambda x: _pay_cat(x) if pd.notna(x) else None)
        # §4: cancelled orders, COD and marketplace orders are no customer debt
        orders = orders[orders["day"].notna() & (orders["status"] != "cancelled") & (cats != "cod") & ~market.astype(bool)]
        cats = cats.reindex(orders.index)
        same_day = self.pay.merge(orders[["day"]], left_on="order", right_index=True)
        paid_at_buy = same_day[same_day["day_x"] <= same_day["day_y"]].groupby("order")["amount"].sum()
        orders["paid_at_buy"] = paid_at_buy.reindex(orders.index).fillna(0)
        # §4: only credit sales ('ghi nợ'); without a credit payment class, any order not fully paid on its day
        orders["credit"] = cats.isin(debt_cats) if cats.isin(debt_cats).any() else orders["paid_at_buy"] < orders["total"]
        self.o = orders
        if remain is not None and self.end is None:  # the shop's own figure at the end of its data must agree with ours
            theirs = pd.to_numeric(o.set_index(ids)[remain], errors="coerce").reindex(orders.index).fillna(0)
            ours = self.owed_by_order(sales.df["day"].max())
            if ((ours.reindex(orders.index).fillna(0) - theirs.clip(lower=0)).abs() <= 1).mean() < MATCH_MIN:
                raise ValueError("computed debt disagrees with the shop's remaining-debt column")

    @staticmethod
    def _receipts(tables, order_ids: set, order_table: str, paid: str | None = None) -> pd.DataFrame:
        for name, t in tables.items():
            if name == order_table:
                continue
            key = next((c for c in t.columns if c != "_source" and t[c].dtype != float
                        and t[c].astype(str).str.strip().isin(order_ids).mean() >= 0.9), None)
            if key is None:
                continue
            when = next((c for c in t.columns if c not in (key, "_source") and _is_time(t[c])), None)
            amount = paid if paid in t.columns else _pick([c for c in t.columns if pd.api.types.is_numeric_dtype(t[c])], _AMOUNT)
            if when and amount:
                r = pd.DataFrame({"order": t[key].astype(str).str.strip(),
                                  "day": pd.to_datetime(t[when], errors="coerce", format="mixed").dt.date,
                                  "amount": pd.to_numeric(t[amount], errors="coerce").fillna(0)})
                return r[r["day"].notna() & (r["amount"] > 0)]  # refunds of returned goods are not debt payments
        raise ValueError("no receipts table")

    # ---- queries (X is the end of a day, inclusive) ----
    def owed_by_order(self, x: date) -> pd.Series:
        if self.end is not None:  # remaining-debt column only: known at the end of the data, not before
            if x < self.end:
                raise LookupError("debt before the end of the data needs the payment history")
            left = self.left.reindex(self.o.index).fillna(0)
            return left[left > 0]
        o = self.o[self.o["day"] <= x]
        paid = self.pay[self.pay["day"] <= x].groupby("order")["amount"].sum()
        owed = o["total"] - paid.reindex(o.index).fillna(0)
        return owed[owed > 0]

    def total_owed(self, x: date, min_age: int | None = None) -> float:
        owed = self.owed_by_order(x)
        if min_age is not None:  # 'nợ quá N ngày': age counted from the order day, today = 0
            age = owed.index.map(lambda i: (x - self.o.at[i, "day"]).days)
            owed = owed[age > min_age]
        return float(owed.sum())

    def aging(self, x: date, edges=(7, 15)) -> list[float]:
        owed = self.owed_by_order(x)
        age = pd.Series([(x - self.o.at[i, "day"]).days for i in owed.index], index=owed.index)
        lo, hi = edges
        return [float(owed[age <= lo].sum()), float(owed[(age > lo) & (age <= hi)].sum()), float(owed[age > hi].sum())]

    def by_customer(self, x: date) -> pd.Series:
        owed = self.owed_by_order(x)
        cid = self.o.loc[owed.index, "customer_id"]
        return owed[cid.notna()].groupby(cid[cid.notna()]).sum()  # walk-in debt counts in totals, not per customer

    def added(self, s: date, e: date, customer_id=None) -> float:
        if self.end is not None:
            raise LookupError("credit added in a period needs the payment history")
        o = self.o[self.o["credit"] & (self.o["day"] >= s) & (self.o["day"] <= e)]
        if customer_id is not None:
            o = o[o["customer_id"] == customer_id]
        return float((o["total"] - o["paid_at_buy"]).clip(lower=0).sum())

    def collected(self, s: date, e: date, customer_id=None) -> float:
        if self.end is not None:
            raise LookupError("debt collected in a period needs the payment history")
        credit = self.o[self.o["credit"]]
        if customer_id is not None:
            credit = credit[credit["customer_id"] == customer_id]
        p = self.pay[(self.pay["day"] >= s) & (self.pay["day"] <= e)].merge(credit[["day"]], left_on="order",
                                                                            right_index=True, suffixes=("", "_buy"))
        return float(p.loc[p["day"] > p["day_buy"], "amount"].sum())  # paid on the buying day is paid at purchase


class BookDebt(Debt):
    """§4 debt read off the shop's own debt and installment books (orders with what was left owed after buying)."""

    def __init__(self, sales, orders: pd.DataFrame, pay: pd.DataFrame):
        self.s, self.end = sales, None
        df = sales.df.drop_duplicates("order").set_index("order")
        o = orders.copy()
        for c in ("status", "customer", "customer_id", "payment"):
            o[c] = df[c].reindex(o.index)
        o["day"] = o["day"].where(o["day"].notna(), df["day"].reindex(o.index))
        o = o[o["day"].notna() & (o["status"] != "cancelled")]
        o["paid_at_buy"], o["credit"] = 0.0, True  # the books hold what was still owed once the customer left the shop
        self.o, self.pay = o, pay[["order", "day", "amount"]]
