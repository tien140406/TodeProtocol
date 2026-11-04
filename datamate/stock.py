"""Rulebook §5 stock: what is left at the end of the data, in base units, as [big units, base units], and its value.

Read from the shop's own stock snapshot ('Tồn cuối kỳ', 'Tồn thực', 'Ton kho') or the running balance of a stock
ledger ('TonCuoi'). These hold the end of the data only, so questions about an earlier day are not answered.
"""
import re
from datetime import date

import pandas as pd

from datamate.cleaners import norm_key

_STOCK = r"ton cuoi( ky| ngay)?|ton thuc|ton kho|so luong ton|ton hien tai|toncuoi"


def _name(c) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ")).split())


def _loose(x) -> str:
    return re.sub(r"[\W_]+", "", norm_key(x)) if pd.notna(x) else ""


class Stock:
    def __init__(self, sales):
        self.sales = sales
        keys = {_loose(x): p for x, p in zip(sales.df["code"], sales.df["product"]) if pd.notna(x)}
        keys.update({_loose(p): p for p in sales.df["product"].dropna().unique()})
        for name, t in sales._tables.items():
            qty = next((c for c in t.columns if re.fullmatch(_STOCK, _name(c)) and pd.api.types.is_numeric_dtype(t[c])), None)
            if qty is None:
                continue
            prod = max((c for c in t.columns if c not in (qty, "_source") and not pd.api.types.is_numeric_dtype(t[c])),
                       key=lambda c: t[c].map(_loose).isin(keys).mean(), default=None)
            if prod is None or t[prod].map(_loose).isin(keys).mean() < 0.8:
                continue
            when = next((c for c in t.columns if pd.api.types.is_datetime64_any_dtype(t[c])), None)
            if when is None:
                when = next((c for c in t.columns if re.search(r"ngay|thoi gian", _name(c))), None)
            d = t.assign(_p=t[prod].map(_loose).map(keys), _q=pd.to_numeric(t[qty], errors="coerce"))
            if when is not None:  # a ledger: the balance after the last movement of each item
                d = d.assign(_t=pd.to_datetime(d[when], errors="coerce")).sort_values("_t").groupby("_p").tail(1)
            self.left = d.dropna(subset=["_p"]).groupby("_p")["_q"].last()
            unit = next((c for c in t.columns if re.fullmatch(r"dvt|don vi( tinh)?", _name(c))), None)
            self.base = (d.dropna(subset=["_p"]).groupby("_p")[unit].last().map(_name).to_dict() if unit else {})
            self.until = sales.df["day"].max()
            return
        raise ValueError("no stock table")

    def units(self, product: str) -> dict[str, float]:
        """{unit: base units per unit} from the sale lines of the item."""
        df = self.sales.df
        d = df[(df["product"] == product) & df["unit"].notna() & (df["qty"] > 0)]
        ratio = (d["base_qty"] / d["qty"]).round(6)
        return {norm_key(u): r.mode().iloc[0] for u, r in ratio.groupby(d["unit"])} if len(d) else {}

    def left_at(self, product: str, x: date) -> float | None:
        if x < self.until or product not in self.left.index:
            return None  # the snapshot is the end of the data only
        return float(self.left[product])

    def value(self, x: date) -> float | None:
        """Stock left x the catalog's cost per base unit, items in stock only (rulebook §5)."""
        if x < self.until:
            return None
        for t in self.sales._tables.values():
            cost = next((c for c in t.columns if re.fullmatch(r"gia von( hien tai| hang)?", _name(c))
                         and pd.api.types.is_numeric_dtype(t[c])), None)
            if cost is None:
                continue
            keys = {**{_loose(x): p for x, p in zip(self.sales.df["code"], self.sales.df["product"]) if pd.notna(x)},
                    **{_loose(p): p for p in self.sales.df["product"].dropna().unique()}}
            prod = max((c for c in t.columns if c not in (cost, "_source") and not pd.api.types.is_numeric_dtype(t[c])),
                       key=lambda c: t[c].map(_loose).isin(keys).mean(), default=None)
            if prod is None or t[prod].map(_loose).isin(keys).mean() < 0.8:
                continue
            unit_cost = t.assign(_p=t[prod].map(_loose).map(keys)).dropna(subset=["_p"]).groupby("_p")[cost].first()
            left = self.left[self.left > 0]
            if not left.index.isin(unit_cost.index).all():
                return None  # an item in stock without a catalog cost
            return float((left * unit_cost.reindex(left.index)).sum())
        return None
