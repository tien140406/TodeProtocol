"""Rulebook §5 purchases (nhập hàng): money spent in a period, average purchase price, top supplier.

Tables are found by code: a purchase lines table (name mentions 'nhập', has quantity and price or amount) and,
when the date or status lives elsewhere, a purchase header joined on the receipt id.
"""
import re

import pandas as pd

from datamate.cleaners import norm_key


def _name(c) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ")).split())


def _find(cols, rx, numeric=None, df=None):
    for c in cols:
        if c == "_source" or not re.search(rx, _name(c)):
            continue
        if numeric is not None and df is not None and pd.api.types.is_numeric_dtype(df[c]) != numeric:
            continue
        return c
    return None


class Imports:
    def __init__(self, sales):
        t = sales._tables
        cands = [k for k in t if re.search(r"nhap", _name(k))]
        lines = next((k for k in cands if _find(t[k].columns, r"^(so luong|sl)( nhap)?$|^sl$", True, t[k]) is not None
                      and (_find(t[k].columns, r"gia nhap|^don gia", True, t[k]) or _find(t[k].columns, r"thanh tien", True, t[k]))),
                     None)
        if lines is None:
            raise ValueError("no purchase lines")
        L = t[lines]
        rid = _find(L.columns, r"ma nhap|so phieu|ma phieu|ma don nhap|phieu nhap")
        self.qty = _find(L.columns, r"^(so luong|sl)( nhap)?$|^sl$", True, L)
        self.price = _find(L.columns, r"gia nhap|^don gia", True, L)
        self.amount = _find(L.columns, r"thanh tien", True, L)
        self.unit = _find(L.columns, r"^dvt|don vi")
        self.product = next((c for c in L.columns if c != "_source" and not pd.api.types.is_numeric_dtype(L[c])
                             and (L[c].astype(str).map(norm_key).isin(set(sales.df["product"].dropna().map(norm_key)))
                                  | L[c].astype(str).map(norm_key).isin(set(sales.df["code"].dropna().astype(str).map(norm_key)))).mean() >= 0.8),
                            None)
        head = next((k for k in cands if k != lines and rid and rid in t[k].columns), None)
        H = t[head] if head else None
        src = H if H is not None else L
        when = _find(src.columns, r"ngay nhap|^thoi gian|^ngay|nhap kho")
        if when is None or rid is None and H is not None:
            raise ValueError("no purchase date")
        self.status = _find(src.columns, r"trang thai|tinh trang")
        self.supplier = _find(src.columns, r"nha cung cap|ncc")
        self.total = _find(H.columns, r"can tra ncc|tong gia tri nhap|tong tien", True, H) if H is not None else None
        L = L.assign(_amt=(pd.to_numeric(L[self.amount], errors="coerce") if self.amount
                           else pd.to_numeric(L[self.qty], errors="coerce") * pd.to_numeric(L[self.price], errors="coerce")))
        if H is not None:
            hk = H.drop_duplicates(rid).set_index(H.drop_duplicates(rid)[rid].astype(str).str.strip())
            key = L[rid].astype(str).str.strip()
            L = L.assign(_day=pd.to_datetime(key.map(hk[when]), errors="coerce").dt.date,
                         _status=key.map(hk[self.status]) if self.status else None,
                         _supplier=key.map(hk[self.supplier]) if self.supplier else None)
            Hh = hk.assign(_day=pd.to_datetime(hk[when], errors="coerce").dt.date)
        else:
            L = L.assign(_day=pd.to_datetime(L[when], errors="coerce").dt.date, _status=L[self.status] if self.status else None,
                         _supplier=L[self.supplier] if self.supplier else None)
            Hh = None
        bad = lambda v: pd.notna(v) and bool(re.search(r"huy|cancel", norm_key(v)))  # noqa: E731
        self.L = L[~L["_status"].map(bad)] if self.status else L
        self.H = (Hh[~Hh[self.status].map(bad)] if self.status else Hh) if Hh is not None else None
        self.rid, self.sales = rid, sales

    def spent(self, s, e) -> float:
        """Total of purchase receipts dated in the period, cancelled receipts left out."""
        if self.H is not None and self.total:
            h = self.H[(self.H["_day"] >= s) & (self.H["_day"] <= e)]
            return float(pd.to_numeric(h[self.total], errors="coerce").sum())
        L = self.L[(self.L["_day"] >= s) & (self.L["_day"] <= e)]
        return float(L["_amt"].sum())

    def avg_price(self, s, e, product: str, unit: str) -> float | None:
        """Average purchase price weighted by quantity, in the purchase unit (rulebook §5)."""
        if self.product is None or self.unit is None:
            return None
        from datamate.sales import Sales
        L = self.L[(self.L["_day"] >= s) & (self.L["_day"] <= e)]
        sold = self.sales.df[self.sales.df["product"] == product]["code"].dropna().astype(str).unique()
        keys = {product, *sold}  # purchase lines may carry the item code where sales show the name
        L = L[pd.concat([Sales.match(L[self.product].astype(str), k) for k in keys], axis=1).any(axis=1)]
        if L.empty or set(L[self.unit].map(lambda u: " ".join(_name(u).split()))) != {unit}:
            return None  # bought in several units, or not in the asked one
        q = pd.to_numeric(L[self.qty], errors="coerce")
        return float(L["_amt"].sum() / q.sum()) if q.sum() else None

    def top_supplier(self, s, e) -> str | None:
        if not self.supplier:
            return None
        L = self.L[(self.L["_day"] >= s) & (self.L["_day"] <= e)]
        if self.H is not None and self.total:
            h = self.H[(self.H["_day"] >= s) & (self.H["_day"] <= e)]
            by = h.groupby(self.supplier)[self.total].sum()
        else:
            by = L.groupby("_supplier")["_amt"].sum()
        if by.empty:
            return None
        top = by.sort_values(ascending=False)
        if len(top) > 1 and top.iloc[0] == top.iloc[1]:
            return None
        best = str(top.index[0])
        for name, tb in self.sales._tables.items():  # supplier code -> name from the supplier list, if there is one
            if re.search(r"nhap", _name(name)):
                continue
            key = next((c for c in tb.columns if c != "_source" and (tb[c].astype(str) == best).sum() == 1
                        and tb[c].nunique() == len(tb)), None)
            nm = _find([c for c in tb.columns if c != key], r"^ten$|^ten goi$|ten (ncc|nha cung cap|cong ty)") if key else None
            if nm:
                return str(tb.loc[tb[key].astype(str) == best, nm].iloc[0])
        return best
