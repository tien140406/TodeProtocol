"""Rulebook §4 (công nợ) over a shop's orders and payment receipts.

Found by code, not by the profile: the order total the customer owes (after order discount, incl. shipping) and a
receipts table (order id, time, amount). When the shop also records a 'remaining debt' column, the computed debt
at the end of the data must match it, or the shop gets no debt answers (a wrong reading costs every question).
"""
import re
from datetime import date

import pandas as pd

from datamate.cleaners import norm_key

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


class Debt:
    def __init__(self, sales, debt_cats=("debt",)):
        self.s = sales
        p, tables = sales.p, sales._tables
        if not p.get("orders"):
            raise ValueError("no order table")
        ot, key = p["orders"]["table"], p["orders"]["order_id"]
        o = tables[ot].drop_duplicates(key)
        total = _pick([c for c in o.columns if pd.api.types.is_numeric_dtype(o[c])], _TOTAL)
        if total is None:
            raise ValueError("no order total column")
        df = sales.df.drop_duplicates("order").set_index("order")
        ids = o[key].astype(str).str.strip()
        orders = pd.DataFrame({"total": pd.to_numeric(o[total], errors="coerce").fillna(0).to_numpy()}, index=ids)
        for c in ("day", "status", "customer", "customer_id", "payment"):
            orders[c] = df[c].reindex(orders.index)
        if not orders["payment"].notna().any():  # profile left payment out: the order table's method column
            pm = _pick([c for c in o.columns if o[c].nunique() <= 20], _METHOD)
            if pm:
                orders["payment"] = o.set_index(ids)[pm].reindex(orders.index)
        ch = _pick([c for c in o.columns if o[c].nunique() <= 30], _CHANNEL)
        market = (o.set_index(ids)[ch].reindex(orders.index).map(lambda v: bool(pd.notna(v) and re.search(_MARKETPLACE,
                  norm_key(v)))) if ch else pd.Series(False, index=orders.index))
        self.pay = self._receipts(tables, set(orders.index), ot)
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
        remain = _pick([c for c in o.columns if pd.api.types.is_numeric_dtype(o[c])], _REMAIN)
        if remain is not None:  # the shop's own figure at the end of its data must agree with ours
            theirs = pd.to_numeric(o.set_index(ids)[remain], errors="coerce").reindex(orders.index).fillna(0)
            ours = self.owed_by_order(sales.df["day"].max())
            if ((ours.reindex(orders.index).fillna(0) - theirs.clip(lower=0)).abs() <= 1).mean() < MATCH_MIN:
                raise ValueError("computed debt disagrees with the shop's remaining-debt column")

    @staticmethod
    def _receipts(tables, order_ids: set, order_table: str) -> pd.DataFrame:
        for name, t in tables.items():
            if name == order_table:
                continue
            key = next((c for c in t.columns if c != "_source" and t[c].dtype != float
                        and t[c].astype(str).str.strip().isin(order_ids).mean() >= 0.9), None)
            if key is None:
                continue
            when = next((c for c in t.columns if c not in (key, "_source") and _is_time(t[c])), None)
            amount = _pick([c for c in t.columns if pd.api.types.is_numeric_dtype(t[c])], _AMOUNT)
            if when and amount:
                r = pd.DataFrame({"order": t[key].astype(str).str.strip(),
                                  "day": pd.to_datetime(t[when], errors="coerce", format="mixed").dt.date,
                                  "amount": pd.to_numeric(t[amount], errors="coerce").fillna(0)})
                return r[r["day"].notna() & (r["amount"] > 0)]  # refunds of returned goods are not debt payments
        raise ValueError("no receipts table")

    # ---- queries (X is the end of a day, inclusive) ----
    def owed_by_order(self, x: date) -> pd.Series:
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
        o = self.o[self.o["credit"] & (self.o["day"] >= s) & (self.o["day"] <= e)]
        if customer_id is not None:
            o = o[o["customer_id"] == customer_id]
        return float((o["total"] - o["paid_at_buy"]).clip(lower=0).sum())

    def collected(self, s: date, e: date, customer_id=None) -> float:
        credit = self.o[self.o["credit"]]
        if customer_id is not None:
            credit = credit[credit["customer_id"] == customer_id]
        p = self.pay[(self.pay["day"] >= s) & (self.pay["day"] <= e)].merge(credit[["day"]], left_on="order",
                                                                            right_index=True, suffixes=("", "_buy"))
        return float(p.loc[p["day"] > p["day_buy"], "amount"].sum())  # paid on the buying day is paid at purchase
