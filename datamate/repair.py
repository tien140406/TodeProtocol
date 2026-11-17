"""Rulebook §6 'Sửa xe': a repair book where each row is one visit (ticket) of one vehicle.

Found by code: the lines table has a vehicle column holding model and plate ('wave alpha 50K2-994.07'), a jobs
column ('bdtq + vs nồi') and warranty tickets marked in a note ('bảo hành'). Rulebook: tickets and visits count
warranty tickets; the average per ticket and the warranty rate use paid tickets; vehicles are told apart by plate; a
regular vehicle has 2+ paid tickets in the period; a ticket 'does' a job once, warranty tickets never.
"""
import re

import pandas as pd

from datamate.cleaners import norm_key

PLATE = re.compile(r"\b(\d{2}\s?[A-Z]{1,2}\d?)\s?[-.\s]?\s?(\d{3}\.?\d{2}|\d{4,5})\b", re.I)

# job -> (what a ticket's job item must contain, what it must not): the shop's own shorthand, read per the rulebook
JOBS = {
    "thay nhot": (r"nhot|castrol|motul|shell|\bdau may\b", r"lap|hop so|\bvo\b"),  # 'nhớt' alone = engine oil
    "nhot lap": (r"\blap\b|hop so", None),
    "va": (r"\bva\b", None),
    "thay ruot": (r"\bruot\b", r"\bva\b"),  # 'ruột' alone = a new tube, not a patch
    "bao duong": (r"\bbd\b|bdtq|bao duong", None),
    "rua xe": (r"\brua\b", None),
    "sua dien": (r"(sua|lam) dien", r"bong|den|ac quy|\bbinh\b"),  # 'sửa điện' never a bulb or battery
    "ve sinh noi": (r"noi", None),
    "thay bo thang": (r"\bbo\b|ma phanh|bo thang|thang", None),
    "bugi": (r"bugi", None),
    "loc gio": (r"loc gio", None),
    "chinh sen": (r"chinh sen|sen|xich|nhong", None),
    "ac quy": (r"ac quy|\bbinh\b", None),
    "nuoc mat": (r"nuoc mat", None),
}
# how a question names each job (folded)
ASKED = {
    "thay nhot": r"(thay nhot|nhot may|\bnhot\b)(?! (lap|hop so))", "nhot lap": r"nhot lap|nhot hop so|thay lap",
    "va": r"\bva (xe|ruot|lop|vo)\b|\bva\b", "thay ruot": r"thay ruot|ruot moi|\bruot\b", "bao duong": r"bao duong",
    "rua xe": r"rua xe", "sua dien": r"sua dien|lam dien", "ve sinh noi": r"(ve sinh|lam) noi|\bnoi\b",
    "thay bo thang": r"bo thang|ma phanh|\bphanh\b", "bugi": r"bugi", "loc gio": r"loc gio",  # not 'thang' (= tháng)
    "chinh sen": r"sen|xich|nhong", "ac quy": r"ac quy|binh", "nuoc mat": r"nuoc mat",
}


def _items(cell) -> list[str]:
    return [norm_key(x) for x in re.split(r"\s*[,;+/]\s*|\s+va\s+", str(cell)) if x.strip()] if pd.notna(cell) else []


class Repair:
    def __init__(self, sales):
        L, lp = sales.L, sales.p["lines"]
        cols = [c for c in L.columns if c != "_source" and not pd.api.types.is_numeric_dtype(L[c])
                and not pd.api.types.is_datetime64_any_dtype(L[c])]
        veh = next((c for c in cols if L[c].astype(str).str.contains(PLATE).mean() >= 0.8), None)
        jobs = next((c for c in cols if c != veh and re.search(r"lam gi|cong viec|noi dung|viec|hang muc", norm_key(c))), None)
        if veh is None or jobs is None:
            raise ValueError("no repair book")
        note = next((c for c in cols if re.search(r"ghi chu|note", norm_key(c))), None)
        df = sales.df
        plate = L[veh].astype(str).str.extract(PLATE)
        self.t = pd.DataFrame({
            "day": df["day"], "staff": df["staff"], "amount": df["amount"],
            "plate": (plate[0].str.replace(r"\s", "", regex=True).str.upper() + "-" + plate[1].str.replace(".", "", regex=False)),
            "model": L[veh].astype(str).str.replace(PLATE, "", regex=True).str.strip().map(norm_key),
            "items": L[jobs].map(_items),
            "warranty": L[note].map(lambda v: "bao hanh" in norm_key(v)) if note else df["amount"].eq(0),
        }, index=df.index)

    def tickets(self, s, e, as_of) -> pd.DataFrame:
        d = self.t["day"]
        m = d.notna() & (d <= min(e, as_of))
        return self.t[m & (d >= s)] if s else self.t[m]

    @staticmethod
    def doing(t: pd.DataFrame, job: str) -> pd.DataFrame:
        """Paid tickets with the job among their items (rulebook: a warranty ticket is never a visit for a job)."""
        want, unless = JOBS[job]
        hit = t["items"].map(lambda xs: any(re.search(want, x) and not (unless and re.search(unless, x)) for x in xs))
        return t[hit & ~t["warranty"]]


def asked_job(s: str) -> str | None:
    """The job a folded question asks about (longest match wins: 'nhớt láp' before 'nhớt')."""
    hits = [(m.end() - m.start(), j) for j, rx in ASKED.items() for m in [re.search(rx, s)] if m]
    return max(hits)[1] if hits else None
