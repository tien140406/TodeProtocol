"""Sales profile read off the README's column lists, without the LLM.

Every README has '## Cột trong `file`[, sheet `s`]' sections of '- **column**: description' lines, and the
descriptions come from a small fixed vocabulary ('mã đơn', 'ngày bán', 'thành tiền sau giảm'...). The head of a
description (before ':', ';', '(' or ',') names the column's role. The vocabulary below is the one of the train
READMEs only. A shop whose README this cannot read returns None, and the caller falls back to the LLM profile.
"""
import re
from collections import defaultdict

import pandas as pd

from datamate.cleaners import norm_key

ROLES = {
    "ma don": "order_id",
    "ten hang": "product",
    "ma hang": "product_code",
    "so luong": "qty",
    "so luong ghi theo don vi cua dong": "qty",
    "so luong da doi ra don vi co ban": "base_qty",
    "don vi tinh": "unit",
    "thanh tien sau giam": "amount",
    "tien hang cua don": "order_amount",
    "tong tien hang cua don": "order_amount",
    "ngay ban": "date",
    "thoi diem dat don": "date",
    "trang thai don": "status",
    "ma khach": "customer_code",
    "ten khach": "customer_name",
    "ma nhan vien ban": "staff",
    "hinh thuc thanh toan cua don": "payment",
    "don vi lon": "big_unit",
    "he so": "factor",
    "so luong khach tra lai": "returned_qty",
}
ORDER_ROLES = ("date", "status", "customer_code", "customer_name", "staff", "payment")
STATUS = (  # checked in this order: 'giao thất bại' is cancelled before 'giao' is anything else
    ("cancelled", r"\bhuy\b|cancel|khong giao duoc|giao that bai|khong nhan|bom hang"),
    ("returned", r"tra hang|tra lai|hang tra|hoan (tra|hang|tien)|doi tra|return|refund"),
    ("shipping", r"dang (giao|gui|van chuyen|xu ly)|cho giao|chua giao|shipping|pending"),
    ("completed", r"hoan thanh|hoan tat|xong|da giao|da lay|thanh cong|complete|done|success|^ok$"),
)
WALK_IN = r"^(khach le|khach vang lai|vang lai|le|kl)$"


def readme_columns(readme: str) -> list[tuple[str, str | None, str, str]]:
    """(file, sheet, column, description head) for every column listed in a 'Cột trong' section."""
    out, cur = [], None
    for line in readme.splitlines():
        m = re.match(r"^## Cột trong `([^`]+)`(?:, sheet `([^`]+)`)?", line)
        if m:
            cur = (m[1], m[2])
            continue
        if line.startswith("#"):
            cur = None
            continue
        m = re.match(r"^- \*\*(.+?)\*\*: (.+)$", line)
        if cur and m:
            out.append((cur[0], cur[1], m[1].strip(), norm_key(re.split(r"[:;(,]", m[2])[0])))
    return out


def _from(df: pd.DataFrame, file: str, sheet: str | None) -> bool:
    if "_source" not in df.columns:
        return False
    name = re.compile(".+".join(map(re.escape, re.split(r"<[^>]+>", file))))  # 'BanHang_T<tháng>_<năm>.xlsx'
    for s in df["_source"].dropna().astype(str).unique():
        f, _, sh = s.partition("|")
        if name.fullmatch(f) and (sheet is None or sh == sheet):
            return True
    return False


def _table(b, file: str, sheet: str | None, col: str) -> str | None:
    has = [k for k, t in b.tables.items() if col in t.df.columns]
    hits = [k for k in has if _from(b.tables[k].df, file, sheet)]
    hits = hits or has  # a file the loader renamed: the column name alone, when only one table has it
    return hits[0] if len(hits) == 1 else None


def classify_status(values) -> dict[str, list[str]]:
    """Status values grouped by keyword; a value no keyword matches is left out (the validator reports it)."""
    groups = {c: [] for c, _ in STATUS}
    for v in values:
        k = norm_key(v)
        cat = next((c for c, rx in STATUS if re.search(rx, k)), None)
        if cat:
            groups[cat].append(v)
    return groups


def readme_profile(b) -> dict | None:
    found = defaultdict(list)  # role -> [(table, column)]
    for file, sheet, col, head in readme_columns(b.readme or ""):
        role = ROLES.get(head)
        t = _table(b, file, sheet, col) if role else None
        if t:
            found[role].append((t, col))

    def col(t, role):
        return next((c for tt, c in found[role] if tt == t), None)

    lines = [t for t in b.tables if (col(t, "product") or col(t, "product_code")) and col(t, "qty") and col(t, "amount")]
    if len(lines) == 1:
        lt = lines[0]
        name, code = col(lt, "product"), col(lt, "product_code")
        lp = {"table": lt, "order_id": col(lt, "order_id"), "product": name or code, "product_code": code if name else None,
              "qty": col(lt, "qty"), "unit": col(lt, "unit"), "base_qty": col(lt, "base_qty"), "amount": col(lt, "amount")}
    else:
        heads = [t for t in b.tables if col(t, "order_amount")]
        if lines or len(heads) != 1:
            return None
        lt = heads[0]  # order-level table only: 'tiền hàng của đơn' is the revenue of the order
        lp = {"table": lt, "order_id": col(lt, "order_id"), "product": None, "qty": None, "amount": col(lt, "order_amount")}
    others = {t for t, _ in found["order_id"] if t != lt and any(col(t, r) for r in ORDER_ROLES)}
    orders = {"table": others.pop(), "order_id": None} if len(others) == 1 and lp["order_id"] else None
    if orders:
        orders["order_id"] = col(orders["table"], "order_id")
    tables = [lt] + ([orders["table"]] if orders else [])

    def role(r):
        return next(((t, col(t, r)) for t in tables if col(t, r)), None)

    p = {"lines": lp, "orders": orders}
    d = role("date")
    if not d:
        return None
    p["date"] = {"table": d[0], "column": d[1]}
    st = role("status")
    p["status"] = None
    if st:
        vals = b.tables[st[0]].df[st[1]].dropna().astype(str).unique()
        p["status"] = {"table": st[0], "column": st[1], **classify_status(vals)}
    c = role("customer_code") or role("customer_name")  # rulebook §3: a shop with customer codes counts codes
    p["customer"] = None
    if c:
        vals = b.tables[c[0]].df[c[1]].dropna().astype(str).unique()
        p["customer"] = {"table": c[0], "name": c[1], "walk_in": [v for v in vals if re.match(WALK_IN, norm_key(v))]}
    s, pay = role("staff"), role("payment")
    p["staff"] = {"table": s[0], "name": s[1]} if s else None
    p["payment"] = {"table": pay[0], "column": pay[1]} if pay else None
    neg = bool(lp["qty"]) and bool((pd.to_numeric(b.tables[lt].df[lp["qty"]], errors="coerce") < 0).any())
    p["returns"] = {"negative_qty": neg, "table": None, "order_id": None, "qty": None}
    for t, q in found["returned_qty"]:
        if col(t, "order_id"):
            p["returns"].update(table=t, order_id=col(t, "order_id"), qty=q)
            break
    p["units"] = None
    for t, u in found["big_unit"]:
        prod, f = col(t, "product") or col(t, "product_code"), col(t, "factor")
        if prod and f:
            p["units"] = {"table": t, "product": prod, "unit": u, "factor": f}
            break
    return p


def non_goods(readme: str) -> list[str]:
    """Regexes for the item names a README sentence calls 'không phải hàng' ('Voucher', 'Dùng <n> điểm', 'Phí ship').

    A README that writes 'dòng hàng "Phí phục vụ"' (a fee that counts as revenue) gives nothing: only the sentences
    saying the lines are no goods do.
    """
    out = []
    for sent in re.split(r"(?<=[.;])\s+|\n", readme or ""):
        if re.search(r"không phải (mặt )?hàng", sent):
            for name in re.findall(r"[\"“]([^\"”]{2,40})[\"”]", sent):
                out.append(r"\s*" + r".+?".join(map(re.escape, re.split(r"<[^>]+>", name.strip()))) + r"\s*")
    return out


def unit_factors(readme: str) -> list[list]:
    """[product, big unit, factor] for every '1 <big> = <n> <base>' the README writes about named products.

    Two shapes: a list ('  - Coca Cola 330ml: 1 lốc = 6 lon') and a sentence naming the products
    ('Ống PVC D32 cây 4m, Ống PVC D50 cây 4m bán theo bó, 1 bó = 10 cây').
    """
    out = []
    for line in (readme or "").splitlines():
        m = re.match(r"^\s*-\s*([^*:][^:]*?):\s*1\s+(.+?)\s*=\s*([\d.,]+)\s*\S+\s*$", line)
        if m:
            out.append([m[1].strip(), m[2].strip(), float(m[3].replace(",", "."))])
            continue
        m = re.search(r":\s*([^:]+?)\s+bán theo (\S+?),\s*1\s+\2\s*=\s*([\d.,]+)\s*\S+", line)
        if m:
            out += [[p.strip(), m[2], float(m[3].replace(",", "."))] for p in m[1].split(",") if p.strip()]
    return out


def debt_columns(readme: str) -> dict:
    """Debt columns the README names in its conventions ('**Tiền thu** là số tiền trả lần đó; **Tổng thanh toán** là
    số khách phải trả cho cả đơn'; '**Nợ** là số khách còn nợ của đơn, tính đến hết ngày cuối dữ liệu')."""
    out = {}
    for name, what in re.findall(r"\*\*([^*]+)\*\*\s+là\s+([^;.\n]+)", readme or ""):
        w = norm_key(what)
        if w.startswith("so tien tra lan do"):
            out.setdefault("paid", name.strip())
        elif w.startswith("so khach phai tra cho ca don"):
            out.setdefault("total", name.strip())
        elif w.startswith("so khach con no cua don"):
            out.setdefault("remain", name.strip())
            out["remain_at_end"] = "tinh den het ngay cuoi du lieu" in w
    # 'ghi chú nợ ở **Note** là tình trạng của đơn tính đến hết ngày cuối dữ liệu': the debt state is written in a note
    m = re.search(r"ghi chú nợ ở \*\*([^*]+)\*\*[^.\n]*tính đến hết ngày cuối dữ liệu", readme or "")
    if m and "remain" not in out:
        out.update(note=m[1].strip(), remain_at_end=True)
    return out
