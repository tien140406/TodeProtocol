"""Rulebook §5 lots and expiry dates: what is left of each lot on a day, its expiry and its own purchase cost.

Found by code from the column roles, not by the profile: a lot table (lot id, item, expiry, quantity imported in
base units, import slip), the per-lot sale allocations (order, lot, quantity, quantity returned), the import slips'
dates and, when the import lines carry a price, each lot's cost per base unit. Left on day D = imported by D - sold
from the lot in valid-status orders placed by D + returned to it (rulebook: returned goods go back to their lot).
"""
import re
from datetime import date

import pandas as pd

from datamate.cleaners import norm_key


def _n(c) -> str:
    return norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ").strip()


def _find(cols, rx) -> str | None:
    return next((c for c in cols if c != "_source" and re.search(rx, _n(c))), None)


_LOT = r"^(ma )?lo( hang)?$|^ma lo$"
_EXPIRY = r"^(hsd|han su dung|han dung)$"
_ITEM = r"^(ma (hang|hang hoa|mon|sku|sp|san pham|hh)|ma hanghoa)$"
_SLIP = r"^ma (phieu nhap|nhap hang|don nhap)$|^so phieu$"


class Lots:
    def __init__(self, sales):
        self.s = sales
        tables = sales._tables
        best = None
        for name, t in tables.items():  # the lot table: base-unit quantity preferred over the purchase unit
            lot, exp, item = _find(t.columns, _LOT), _find(t.columns, _EXPIRY), _find(t.columns, _ITEM)
            qty = _find(t.columns, r"(sl|so luong).*(co ban|quy doi|le)|slnhapquydoi|sl nhap quy doi") \
                or _find(t.columns, r"^(sl nhap|so luong nhap|so luong)$")
            if lot and exp and item and qty and t[lot].astype(str).nunique() >= 0.9 * len(t):
                score = 1 if re.search(r"co ban|quy doi|le", _n(qty)) else 0
                if best is None or score > best[0]:
                    best = (score, name, lot, exp, item, qty)
        if best is None:
            raise ValueError("no lot table")
        _, name, lot, exp, item, qty = best
        t = tables[name]
        self.lots = pd.DataFrame({"lot": t[lot].astype(str).str.strip(), "item": t[item].astype(str).str.strip(),
                                  "expiry": pd.to_datetime(t[exp], errors="coerce").dt.date,
                                  "qty": pd.to_numeric(t[qty], errors="coerce").fillna(0)}).dropna(subset=["expiry"])
        self.lots = self.lots.drop_duplicates("lot").set_index("lot")
        slip = _find(t.columns, _SLIP)
        self.lots["imported"] = None
        if slip:  # the import slip's date (a slip header table with the same slip column and a date)
            ids = t.set_index(t[lot].astype(str).str.strip())[slip].astype(str).str.strip()
            for hn, h in tables.items():
                hs = _find(h.columns, _SLIP)
                when = next((c for c in h.columns if pd.api.types.is_datetime64_any_dtype(h[c])), None)
                if hn != name and hs and when and h[hs].astype(str).str.strip().isin(set(ids)).mean() >= 0.9:
                    day = h.drop_duplicates(hs).set_index(h.drop_duplicates(hs)[hs].astype(str).str.strip())[when]
                    self.lots["imported"] = ids.reindex(self.lots.index).map(pd.to_datetime(day).dt.date)
                    break
        self.alloc = self._allocations(tables, set(self.lots.index))
        self.cost = self._costs(tables, name)

    def _allocations(self, tables, lot_ids: set) -> pd.DataFrame:
        orders = set(self.s.df["order"].astype(str))
        for name, t in tables.items():
            lot = _find(t.columns, _LOT)
            if not lot or t[lot].astype(str).str.strip().isin(lot_ids).mean() < 0.9:
                continue
            key = next((c for c in t.columns if c not in (lot, "_source")
                        and t[c].astype(str).str.strip().isin(orders).mean() >= 0.9), None)
            qty = _find([c for c in t.columns if not re.search(r"tra", _n(c))], r"(sl|so luong)")
            back = _find(t.columns, r"(sl|so luong).*tra|tra.*(sl|so luong)|sltra")
            if key and qty:
                return pd.DataFrame({"order": t[key].astype(str).str.strip(), "lot": t[lot].astype(str).str.strip(),
                                     "qty": pd.to_numeric(t[qty], errors="coerce").fillna(0),
                                     "back": pd.to_numeric(t[back], errors="coerce").fillna(0) if back else 0.0})
        raise ValueError("no lot allocation table")

    def _costs(self, tables, lot_table: str) -> pd.Series | None:
        """Cost per base unit of each lot from its import line: price x quantity of the line / base quantity of the lot."""
        for name, t in tables.items():
            if name == lot_table:
                continue
            lot = _find(t.columns, _LOT)
            price = _find(t.columns, r"^(don gia|don gia nhap|gia nhap|dongianhap)$")
            qty = _find(t.columns, r"^(sl|so luong|sl nhap|so luong nhap)$")
            if lot and price and qty and t[lot].astype(str).str.strip().isin(set(self.lots.index)).mean() >= 0.9:
                v = (pd.to_numeric(t[price], errors="coerce") * pd.to_numeric(t[qty], errors="coerce"))
                value = v.groupby(t[lot].astype(str).str.strip()).sum()
                return (value / self.lots["qty"].replace(0, pd.NA)).astype(float)
        return None

    def left(self, d: date) -> pd.DataFrame:
        """Lots with their quantity left at the end of day d (only lots already imported by then)."""
        lots = self.lots[self.lots["imported"].isna() | (self.lots["imported"] <= d)].copy()
        o = self.s.df.drop_duplicates("order").set_index("order")
        day, status = o["day"], o["status"]
        a = self.alloc
        a = a[a["order"].map(day).le(d).fillna(False) & a["order"].map(status).ne("cancelled")]
        used = (a["qty"] - a["back"]).groupby(a["lot"]).sum()
        lots["left"] = lots["qty"] - used.reindex(lots.index).fillna(0)
        return lots

    def names(self) -> dict:
        df = self.s.df.dropna(subset=["product"])
        return {str(c).strip(): p for c, p in zip(df["code"], df["product"])}
