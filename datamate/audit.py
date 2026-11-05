"""Check a sales profile against the shop's own data, and repair the column choices that fail.

No answers are needed: the data has to agree with itself. Line amount ~ quantity x unit price, every line has a sale
day, a handful of orders are cancelled or returned, an item sold in a big unit has a conversion factor. A profile
that fails and cannot be repaired is not used by the router (a wrong answer costs a point, an abstention none).
All checks stay silent on the 30 train shops, whose profiles are known to be right.
"""
import re
from datetime import date, timedelta

import pandas as pd

from datamate.cleaners import norm_key
from datamate.readme_profile import ROLES, readme_profile
from datamate.sales import Sales

PRICE = re.compile(r"^(don gia|gia ban|gia|dg|price|unit price|gia sp|gia san pham|don gia ban|gia ban le)$")
AMOUNT_MIN = 0.9      # share of priced lines whose amount is between 45% and 100% of qty x price
DATE_NA_MAX = 0.02    # share of lines without a sale day
STATUS_MAX = 0.4      # share of orders cancelled, or returned
UNIT_MAX = 0.01       # share of lines sold in another unit than the item's usual one, without a factor
SCALE_MIN = 1.3       # 2+ units cost at least 1.3x one unit (2 units at a 35% discount still do)
YEARS_BACK = 5        # sale days older than this before the README's last data day are a wrong column
# README descriptions that rule a column out of a role ('TongTien: số khách phải trả cho cả đơn' is no revenue)
NOT_ROLE = {
    ("lines", "amount"): r"^(don gia|gia von|gia nhap|gia ban|so khach phai tra|tong tien don|da thanh toan|da thu"
                         r"|da tra|con no|chua tra|giam gia|tien giam|phi giao|phi ship|so tien tra|hoa hong)",
    ("lines", "qty"): r"^(so luong nhap|ton|so luong tra|so luong khach tra|so thu tu|so lo)",
    ("date", "column"): r"^(ngay giao|ngay thu|thoi diem thu|han thanh toan|ngay nhap|ngay tao (khach|mat hang|san pham)"
                        r"|ngay dang ky|ngay vao lam|ngay ap dung|ngay het han|han su dung)",
}


def _price_column(s: Sales, b) -> str | None:
    t = b.tables[s.p["lines"]["table"]]
    for c in s.L.columns:
        head = norm_key(re.split(r"[:;(,]", t.descriptions.get(c, ""))[0])
        if (PRICE.match(norm_key(c).replace("_", " ")) or head == "don gia") and c != s.p["lines"].get("amount"):
            return c
    return None


def amount_share(s: Sales, b) -> float | None:
    price = _price_column(s, b) if s.p["lines"].get("qty") else None
    if not price:
        return None
    q, pr, a = s.df["qty"], pd.to_numeric(s.L[price], errors="coerce"), s.df["amount"]
    m = (q > 0) & (pr > 0)
    if m.sum() < 20:
        return None
    r = a[m] / (q[m] * pr[m])
    return float(((r > 0.45) & (r < 1.001)).mean())


def scaling_share(s: Sales) -> float | None:
    """Share of lines of 2+ units that cost clearly more than the same item's 1-unit lines (a unit price does not)."""
    if not s.p["lines"].get("qty") or not s.has_lines:
        return None
    q, a, prod = s.df["qty"], s.df["amount"], s.df["product"]
    one = a[(q == 1) & (a > 0)].groupby(prod[(q == 1) & (a > 0)]).median()
    m = (q >= 2) & prod.isin(one.index)
    if m.sum() < 20:
        return None
    return float((a[m] >= SCALE_MIN * prod[m].map(one)).mean())


def _head(b, table: str | None, col: str | None) -> str:
    t = b.tables.get(table) if table else None
    return norm_key(re.split(r"[:;(,]", t.descriptions.get(col, ""))[0]) if t is not None and col else ""


def readme_conflicts(p: dict, b) -> list[str]:
    """Roles given to a column whose README description says it is something else."""
    probs = []
    for (role, key), rx in NOT_ROLE.items():
        spec = p.get(role) or {}
        table = spec.get("table")
        head = _head(b, table, spec.get(key))
        if head and re.search(rx, head):
            probs.append(f"{key if role == 'lines' else role}: README tả cột '{spec[key]}' là '{head}'")
    return probs


def audit(s: Sales, b) -> list[str]:
    probs = readme_conflicts(s.p, b)
    share = amount_share(s, b)
    if share is not None and share < AMOUNT_MIN:
        probs.append(f"amount: chỉ {share:.0%} dòng có thành tiền khớp số lượng × đơn giá")
    sc = scaling_share(s) if share is None else None  # indirect evidence: only without a price column to check
    if sc is not None and sc < AMOUNT_MIN and not any(x.startswith("amount") for x in probs):
        probs.append(f"amount: chỉ {sc:.0%} dòng mua nhiều có thành tiền lớn hơn dòng mua 1 cùng mặt hàng")
    na = s.df["day"].isna().mean()
    if na > DATE_NA_MAX:
        probs.append(f"date: {na:.0%} dòng không có ngày bán")
    end = getattr(b, "data_end", None)
    if end is not None and s.df["day"].notna().any():
        d = s.df["day"].dropna()
        out = ((d > end) | (d < end - timedelta(days=YEARS_BACK * 366))).mean()
        if out > DATE_NA_MAX:
            probs.append(f"date: {out:.0%} ngày bán nằm ngoài khoảng dữ liệu (hết {end})")
    o = s.df.groupby("order")["status"].first()
    for cat in ("cancelled", "returned"):
        if len(o) and (o == cat).mean() > STATUS_MAX:
            probs.append(f"status: {(o == cat).mean():.0%} đơn là {cat}")
    lp = s.p["lines"]
    if lp.get("unit") and lp.get("qty") and s.has_lines:
        u = s.L[lp["unit"]].astype(str).map(norm_key)
        usual = u.groupby(s.df["product"]).agg(lambda x: x.mode().iloc[0])
        odd = (u != s.df["product"].map(usual)) & (s.df["base_qty"] == s.df["qty"]) & (s.df["qty"] != 0)
        if odd.mean() > UNIT_MAX:
            probs.append(f"units: {odd.mean():.0%} dòng bán theo đơn vị khác mà không có hệ số quy đổi")
    if lp.get("qty") and not (s.p.get("units") or lp.get("base_qty")) and _readme_units(b):
        probs.append("units: README có quy đổi đơn vị mà hồ sơ không dùng")
    return probs


def _readme_units(b) -> dict | None:
    """The unit conversion the README describes: a base-quantity column on the lines, or a factor table."""
    rp = readme_profile(b)
    if not rp:
        return None
    lp = rp["lines"]
    return {"units": rp.get("units"), "base_qty": lp.get("base_qty"), "unit": lp.get("unit"), "table": lp["table"]}         if rp.get("units") or lp.get("base_qty") else None


def _numeric(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "_source" and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]


def repair(p: dict, b, as_of: date) -> tuple[Sales | None, dict, list[str]]:
    """Sales for the profile, after trying other columns for the roles the audit rejects; None if still failing."""
    tables = {k: t.df for k, t in b.tables.items()}
    try:
        s = Sales(tables, p, as_of)
    except Exception as e:
        return None, p, [f"Sales: {type(e).__name__}: {e}"]
    probs = audit(s, b)
    if any(x.startswith("amount") for x in probs):  # another number column of the lines table may be the line amount
        lp, best = p["lines"], None
        for c in _numeric(b.tables[lp["table"]].df):
            if c in (lp.get("qty"), lp.get("amount"), lp.get("base_qty")):
                continue
            alt = {**p, "lines": {**lp, "amount": c}}
            try:
                s2 = Sales(tables, alt, as_of)
            except Exception:
                continue
            share = amount_share(s2, b)
            share = scaling_share(s2) if share is None else share  # no price column: the scaling evidence
            if share is None and ROLES.get(_head(b, lp["table"], c)) in ("amount", "order_amount"):
                share = AMOUNT_MIN  # no quantities to check against: the README naming it the amount will do
            if share is not None and share >= AMOUNT_MIN and not any(x.startswith("amount") for x in audit(s2, b)) \
                    and (best is None or share > best[0]):
                best = (share, alt, s2)
        if best:
            p, s = best[1], best[2]
            probs = audit(s, b)
    ru = _readme_units(b) if any(x.startswith("units") for x in probs) else None
    if ru and ru["table"] == p["lines"]["table"]:  # take the README's conversion
        lp = p["lines"]
        alt = {**p, "units": ru["units"] or p.get("units"),
               "lines": {**lp, "base_qty": ru["base_qty"] or lp.get("base_qty"), "unit": lp.get("unit") or ru["unit"]}}
        try:
            s2 = Sales(tables, alt, as_of)
            if not any(x.startswith("units") for x in audit(s2, b)):
                p, s = alt, s2
                probs = audit(s, b)
        except Exception:
            pass
    if any(x.startswith("date") for x in probs):  # another date column of the same table
        d = p["date"]
        df = b.tables[d["table"]].df
        cands = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and c != d["column"]]
        for c in sorted(cands, key=lambda c: ROLES.get(_head(b, d["table"], c)) != "date"):  # README's sale day first
            alt = {**p, "date": {**d, "column": c}}
            try:
                s2 = Sales(tables, alt, as_of)
            except Exception:
                continue
            if not any(x.startswith("date") for x in audit(s2, b)):
                p, s = alt, s2
                probs = audit(s, b)
                break
    return (None if probs else s), p, probs
