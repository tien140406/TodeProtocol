"""Per-shop sales profile: the LLM maps roles (order id, date, status values, amount...) once per shop; code validates."""
import json
import re

from datetime import date
from pathlib import Path

import pandas as pd

from datamate.audit import repair
from datamate.cleaners import norm_key
from datamate.loader import Business, schema_summary
from datamate.readme_profile import debt_columns, non_goods, readme_profile, unit_factors
from datamate.sales import CATEGORIES, Sales

MAX_ROUNDS = 3
PROFILE_ROWS = int(__import__("os").environ.get("DATAMATE_PROFILE_ROWS", "3"))  # sample rows per table shown to the model
JOIN_MIN = 0.9
RETURNS_MAX = 0.3

INSTRUCTIONS = """Bạn lập HỒ SƠ BÁN HÀNG cho một cửa hàng: cho biết bảng/cột nào đóng vai trò gì, để code tính doanh thu đúng rulebook.
Đọc kỹ README (nhất là mục Quy ước) và danh sách cột, giá trị. Trả về đúng MỘT khối ```json theo khuôn:
{
  "lines":   {"table": <bảng dòng hàng bán>, "order_id": <cột mã đơn>, "product": <cột tên hàng>, "product_code": <cột mã hàng hoặc null>,
              "qty": <cột số lượng theo đơn vị của dòng>, "unit": <cột đơn vị tính hoặc null>,
              "base_qty": <cột số lượng đã quy ra đơn vị cơ bản nếu có, hoặc null>, "amount": <cột thành tiền của dòng, đã trừ giảm giá dòng>},
  "orders":  null hoặc {"table": <bảng cấp đơn nếu đơn tách riêng khỏi dòng hàng>, "order_id": <cột mã đơn ở bảng đó>},
  "date":    {"table": <bảng chứa ngày đặt>, "column": <cột ngày đặt/ngày bán (không phải ngày giao, ngày thu tiền)>},
  "status":  null hoặc {"table": ..., "column": ..., "cancelled": [giá trị nghĩa là huỷ], "returned": [giá trị nghĩa là trả/đổi trả/hoàn],
              "shipping": [giá trị nghĩa là đang giao/đang xử lý], "completed": [giá trị nghĩa là hoàn thành]},
  "returns": {"negative_qty": <true nếu dòng trả hàng ghi số lượng âm>, "table": <bảng phiếu trả hàng riêng hoặc null>, "order_id": <cột mã đơn ở bảng đó hoặc null>,
              "qty": <nếu bảng đó ghi MỌI dòng kèm cột số lượng trả: cột số lượng trả (>0 là có trả); không thì null>},
  "customer": null hoặc {"table": ..., "name": <cột tên hoặc mã khách>, "walk_in": [giá trị nghĩa là khách lẻ/vãng lai]},
  "staff":   null hoặc {"table": ..., "name": <cột nhân viên>},
  "payment": null hoặc {"table": ..., "column": <cột hình thức thanh toán>},
  "units":   null hoặc {"table": <bảng quy đổi đơn vị>, "product": <cột tên hàng>, "unit": <cột đơn vị lớn>, "factor": <cột hệ số>}
}
Không có cột mã đơn (sổ ghi mỗi dòng một lần bán) thì "order_id": null. Không có bảng dòng hàng (chỉ có bảng đơn)
thì "lines" là bảng đơn với "product": null, "qty": null, "amount": cột tiền hàng của đơn (chưa VAT, chưa phí giao).
Trạng thái nghĩa là đơn không thành (không giao được, giao thất bại, khách không nhận, bom hàng) xếp vào "cancelled".
Quy tắc: tên bảng, tên cột phải chép NGUYÊN VĂN từ danh sách (cả tiền tố như "Bao_cao__"). Mọi giá trị trạng thái đã liệt kê phải được xếp vào đúng một nhóm,
chép nguyên văn. Các vai cấp đơn (date, status, customer, staff, payment) chỉ được nằm ở bảng dòng hàng hoặc bảng orders."""


def _col(b: Business, table: str | None, col: str | None, role: str, problems: list[str]):
    if not table or table not in b.tables:
        problems.append(f"{role}: bảng '{table}' không tồn tại")
        return None
    df = b.tables[table].df
    if not col:
        nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        problems.append(f"{role}: chưa chọn cột trong bảng '{table}' (các cột số: {nums})")
        return None
    if col not in df.columns:
        elsewhere = [k for k, t in b.tables.items() if col in t.df.columns]
        hint = f"; cột này có ở bảng {elsewhere}" if elsewhere else ""
        problems.append(f"{role}: cột '{col}' không có trong bảng '{table}'{hint}")
        return None
    return df[col]


def validate_profile(p: dict, b: Business) -> list[str]:
    probs: list[str] = []
    lp = p.get("lines") or {}
    lt = lp.get("table")
    for k in ("order_id", "product", "qty", "amount"):
        if k != "amount" and not lp.get(k):  # optional: no order id (one row = one sale), order-level table only
            continue
        s = _col(b, lt, lp.get(k), f"lines.{k}", probs)
        if s is not None and k in ("qty", "amount") and not pd.api.types.is_numeric_dtype(s):
            probs.append(f"lines.{k}: cột '{lp[k]}' không phải số")
    for k in ("product_code", "unit", "base_qty"):
        if lp.get(k):
            _col(b, lt, lp[k], f"lines.{k}", probs)
    o = p.get("orders")
    order_tables = {lt} | ({o.get("table")} if o else set())
    if o:
        ko = _col(b, o.get("table"), o.get("order_id"), "orders.order_id", probs)
        kl = _col(b, lt, lp.get("order_id"), "lines.order_id", [])
        if ko is not None and kl is not None:
            cover = kl.astype(str).str.strip().isin(set(ko.astype(str).str.strip())).mean()
            if cover < JOIN_MIN:
                probs.append(f"orders: chỉ {cover:.0%} mã đơn của bảng dòng hàng tìm thấy trong '{o['table']}'")
    d = p.get("date") or {}
    s = _col(b, d.get("table"), d.get("column"), "date", probs)
    if s is not None and not pd.api.types.is_datetime64_any_dtype(s):
        probs.append(f"date: cột '{d['column']}' không phải ngày")
    for role, key in (("date", "column"), ("status", "column"), ("customer", "name"), ("staff", "name"), ("payment", "column")):
        spec = p.get(role)
        if spec and spec.get("table") not in order_tables:
            probs.append(f"{role}: bảng '{spec.get('table')}' không phải bảng dòng hàng hay bảng orders")
        elif spec and role != "date":
            _col(b, spec.get("table"), spec.get(key), role, probs)
    st = p.get("status")
    if not st:  # a forgotten status column silently counts cancelled orders as revenue
        for tb in order_tables & set(b.tables):
            cols = [c for c in b.tables[tb].df.columns if re.search(r"trang thai|tinh trang|status", norm_key(c))]
            if cols:
                probs.append(f"status: null nhưng bảng '{tb}' có cột {cols}: khai báo status và xếp nhóm mọi giá trị")
    if st:
        s = _col(b, st.get("table"), st.get("column"), "status", [])
        if s is not None:
            mapped = {norm_key(v) for c in CATEGORIES for v in st.get(c) or []}
            left = [v for v in s.dropna().astype(str).unique() if norm_key(v) not in mapped]
            if re.search(r"ghi chu|note|dien giai|mo ta", norm_key(st.get("column"))):
                # a free-text notes column: unclassified notes count as completed, unless they read like a status
                left = [v for v in left if re.search(r"\bhuy\b|cancel|tra hang|(?<!kiem )tra lai|hoan (tien|hang)|dang giao|chua giao", norm_key(v))]
            if left:
                probs.append(f"status: chưa xếp nhóm các giá trị {left[:20]}")
    ret = p.get("returns") or {}
    if ret.get("table"):
        ids = _col(b, ret.get("table"), ret.get("order_id"), "returns.order_id", probs)
        q = _col(b, ret["table"], ret["qty"], "returns.qty", probs) if ret.get("qty") else None
        kl = _col(b, lt, lp.get("order_id"), "lines.order_id", [])
        if ids is not None and kl is not None:
            if q is not None:
                ids = ids[pd.to_numeric(q, errors="coerce").fillna(0) > 0]
            share = kl.astype(str).str.strip().isin(set(ids.astype(str).str.strip())).mean()
            if share > RETURNS_MAX:  # returns are a few percent of orders, never most of them
                probs.append(f"returns: {share:.0%} dòng hàng thuộc đơn có trong '{ret['table']}', không thể là đơn trả; "
                             "nếu bảng đó ghi mọi dòng thì khai báo returns.qty là cột số lượng trả, không thì table null")
    u = p.get("units")
    if u:
        for k in ("product", "unit", "factor"):
            _col(b, u.get("table"), u.get(k), f"units.{k}", probs)
    return probs


ORDER_ROLES = ("date", "status", "customer", "staff", "payment")


def normalize_profile(p: dict, b: Business) -> dict:
    """Fix structure the model gets wrong but code can infer: nested roles, missing orders join."""
    p = json.loads(json.dumps(p))
    if "non_goods" not in p and non_goods(b.readme):  # README-declared non-goods lines ('Voucher', 'Phí ship')
        p["non_goods"] = non_goods(b.readme)
    if "debt_cols" not in p and debt_columns(b.readme):  # '**Nợ** là số khách còn nợ của đơn, tính đến hết ...'
        p["debt_cols"] = debt_columns(b.readme)
    if "readme_units" not in p and unit_factors(b.readme):  # '1 bó = 10 cây' written in the README, not in a table
        p["readme_units"] = unit_factors(b.readme)
    for spec in p.values():  # 'So_chi_tiet' for 'Bao_cao__So_chi_tiet': the model drops the file prefix
        if isinstance(spec, dict) and spec.get("table") and spec["table"] not in b.tables:
            alt = [k for k in b.tables if k.endswith("__" + spec["table"])]
            if len(alt) == 1:
                spec["table"] = alt[0]
    lp0 = p.get("lines") or {}
    if lp0.get("table") in b.tables and lp0.get("qty") and not lp0.get("base_qty") \
            and re.search(r"co ban|quy doi|quy ra|dv le|\ble\b", _colname(lp0["qty"])):
        df0 = b.tables[lp0["table"]].df  # the model picked the base-unit count as 'qty': use the line count instead
        line_qty = next((c for c in df0.columns if c != lp0["qty"] and pd.api.types.is_numeric_dtype(df0[c])
                         and re.fullmatch(r"slg|sl|so luong|soluong|s l|so luong ban", _colname(c))), None)
        if line_qty:
            lp0["base_qty"], lp0["qty"] = lp0["qty"], line_qty
    u, lines = p.get("units"), p.get("lines") or {}
    if u and not all(u.get(k) for k in ("product", "unit", "factor")) and lines.get("base_qty"):
        p["units"] = None  # base quantities already on the lines; a factor-less unit list adds nothing
    if not p.get("lines") and p.get("orders"):  # order-level table only
        p["lines"] = {"table": p["orders"]["table"], "order_id": p["orders"]["order_id"], "product": None, "qty": None,
                      "amount": p["orders"].get("amount")}
        p["orders"] = None
    lp = p.get("lines") or {}
    for role in (*ORDER_ROLES, "returns", "units", "orders"):
        if isinstance(lp.get(role), dict):
            nested = lp.pop(role)
            p[role] = p.get(role) or nested
        elif role in lp and lp[role] is None:
            lp.pop(role)
    for r in ORDER_ROLES:  # role column named right but put on the lines table: move it to the orders table holding it
        spec, key = p.get(r), ("name" if r in ("customer", "staff") else "column")
        if isinstance(spec, dict) and spec.get("table") in b.tables and spec.get(key)                 and spec[key] not in b.tables[spec["table"]].df.columns:
            t = _orders_table_with(b, lp, spec[key])
            if t:
                spec["table"] = t
    if lp.get("table") in b.tables and not lp.get("product") and not lp.get("amount"):
        lp["amount"] = _named(b.tables[lp["table"]].df, _AMOUNT_NAMES)  # rulebook: 'tiền hàng' of an order = revenue
    st = p.get("status") or {}
    if not _named_like(st.get("column"), _STATUS_NAMES):  # the model often forgets status or names another column
        order_tables = [lp.get("table"), (p.get("orders") or {}).get("table")]
        found = [(tb, c) for tb in order_tables if tb in b.tables
                 for c in [_named(b.tables[tb].df, _STATUS_NAMES)] if c]
        if len(found) == 1:  # values left unclassified are fed back to the model by the validator
            p["status"] = {"table": found[0][0], "column": found[0][1],
                           **{c: st.get(c) or [] for c in ("cancelled", "returned", "shipping", "completed")}}
    if not p.get("status"):  # flat ledgers note returns in a free-text column ('khách mang trả'): it is the status
        notes = _notes_status(b, [lp.get("table"), (p.get("orders") or {}).get("table")])
        if notes:
            p["status"] = notes
    if not p.get("payment"):  # the model often leaves payment out; a payment-method column by name fills it
        order_tables = [lp.get("table"), (p.get("orders") or {}).get("table")]
        found = [(tb, c) for tb in order_tables if tb in b.tables
                 for c in [_named(b.tables[tb].df, _PAYMENT_NAMES)] if c and b.tables[tb].df[c].nunique() <= 20]
        if len(found) == 1:
            p["payment"] = {"table": found[0][0], "column": found[0][1]}
    ret = p.get("returns") or {}
    oid = lp.get("order_id")
    if not ret.get("table") and oid:  # a table with the lines' order id and a 'Số lượng trả' column records the returns
        found = [(k, c) for k, t in b.tables.items() if k != lp.get("table") and oid in t.df.columns
                 for c in t.df.columns if re.search(r"\b(so luong|sl) tra\b", norm_key(c))]
        if len(found) == 1:
            ret = p["returns"] = {**ret, "table": found[0][0], "order_id": oid, "qty": found[0][1]}
    if ret.get("table") in b.tables and not ret.get("qty"):  # 'Số lượng trả' column: the table lists every line
        ret["qty"] = next((c for c in b.tables[ret["table"]].df.columns
                           if re.search(r"\b(so luong|sl) tra\b", norm_key(c))), None)
    others = {(p.get(r) or {}).get("table") for r in ORDER_ROLES} - {None, lp.get("table")}
    if len(others) == 1 and lp.get("order_id") and lp.get("table") in b.tables:
        t = others.pop()
        if t in b.tables and (p.get("orders") or {}).get("table") != t:
            ids = set(b.tables[lp["table"]].df[lp["order_id"]].astype(str).str.strip())
            best = max(((c, b.tables[t].df[c].astype(str).str.strip().isin(ids).mean()) for c in b.tables[t].df.columns
                        if c != "_source"), key=lambda x: x[1], default=(None, 0))
            if best[1] >= JOIN_MIN:
                p["orders"] = {"table": t, "order_id": best[0]}
    if not p.get("customer"):  # a forgotten buyer column makes every debt / customer count 0: fill it by name
        order_tables = [(p.get("orders") or {}).get("table"), lp.get("table")]  # after the orders join is known
        found = [(tb, c) for tb in order_tables if tb in b.tables for c in [_named(b.tables[tb].df, _CUSTOMER_NAMES)] if c]
        if found:
            from datamate.readme_profile import WALK_IN
            tb, c = found[0]
            vals = b.tables[tb].df[c].dropna().astype(str).unique()
            p["customer"] = {"table": tb, "name": c, "walk_in": [v for v in vals if re.match(WALK_IN, norm_key(v))]}
    return p


_AMOUNT_NAMES = ("tien hang", "tong tien hang", "gia tri hang", "tien ban", "thanh tien", "doanh thu")
_PAYMENT_NAMES = ("phuong thuc thanh toan", "hinh thuc thanh toan", "tra bang", "httt", "pttt", "thanh toan bang",
                  "hinh thuc tt", "phuong thuc tt", "payment", "kieu thanh toan")
_CUSTOMER_NAMES = ("ma kh", "ma khach hang", "ma khach", "khach hang", "ten khach hang", "ten khach", "khach",
                   "ten kh", "customer", "khach hang ten")
_STATUS_NAMES = ("trang thai", "tinh trang", "status", "trang thai don", "trang thai don hang", "tinh trang don")


_NOTE_COL = r"ghi chu|note|dien giai|mo ta"
_NOTE_RETURNED = r"tra hang|(?<!kiem )tra lai|(khach|da) (mang )?tra\b|hoan (tien|hang)|doi tra"
_NOTE_CANCELLED = r"\bhuy\b|cancel|bom hang|khong (nhan|giao duoc)|giao that bai"


def _notes_status(b: Business, tables: list) -> dict | None:
    """A notes column whose remarks say 'returned' / 'cancelled', as a status spec (other remarks count as completed)."""
    for tb in tables:
        if tb not in b.tables:
            continue
        df = b.tables[tb].df
        for c in df.columns:
            if not re.search(_NOTE_COL, norm_key(c)):
                continue
            vals = [v for v in df[c].dropna().astype(str).unique()]
            ret = [v for v in vals if re.search(_NOTE_RETURNED, norm_key(v))]
            can = [v for v in vals if re.search(_NOTE_CANCELLED, norm_key(v)) and v not in ret]
            if ret or can:
                return {"table": tb, "column": c, "cancelled": can, "returned": ret, "shipping": [], "completed": []}
    return None


def _colname(c) -> str:
    """'PhuongThucTT' -> 'phuong thuc tt', 'Trạng_thái' -> 'trang thai'."""
    return norm_key(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c))).replace("_", " ")


def _named_like(col, names) -> bool:
    return bool(col) and _colname(col) in names


def _named(df: pd.DataFrame, names) -> str | None:
    """First column (in `names` order) whose normalized name is one of `names`."""
    by = {_colname(c): c for c in df.columns}
    return next((by[n] for n in names if n in by), None)


def _orders_table_with(b: Business, lp: dict, col: str) -> str | None:
    """The one table that has `col` and one row per order of the lines table (same order-id column name)."""
    oid, lt = lp.get("order_id"), lp.get("table")
    if not oid or lt not in b.tables or oid not in b.tables[lt].df.columns:
        return None
    ids = set(b.tables[lt].df[oid].dropna().astype(str).str.strip())
    found = [k for k, tb in b.tables.items() if k != lt and col in tb.df.columns and oid in tb.df.columns
             and tb.df[oid].is_unique and tb.df[oid].astype(str).str.strip().isin(ids).mean() >= JOIN_MIN]
    return found[0] if len(found) == 1 else None


def _extract_json(reply: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", reply, re.S) or re.search(r"(\{.*\})", reply, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None


DRAFTS = 5            # 1 greedy + 4 sampled profile drafts; the commonest usable one wins
DRAFT_TEMPERATURE = 0.7


def _vote_key(p: dict) -> str:
    """The roles that change answers; drafts agreeing on them are the same profile."""
    lp = p.get("lines") or {}
    st = p.get("status") or {}
    cu = p.get("customer") or {}
    return json.dumps([lp.get(k) for k in ("table", "order_id", "product", "product_code", "qty", "base_qty", "amount")]
                      + [(p.get("date") or {}).get("column"), st.get("column"),
                         sorted(map(str, st.get("cancelled", []))), sorted(map(str, st.get("returned", []))),
                         cu.get("name"), (p.get("returns") or {}).get("table")], ensure_ascii=False)


def draft_profiles(b: Business, llm, as_of: date, n: int = DRAFTS) -> tuple[dict | None, list[str]]:
    """n drafts (greedy first); among those the validator and the data audit accept, the commonest by _vote_key
    (ties: the earliest, so the greedy draft). None usable: the greedy draft and its problems."""
    drafts, usable = [], []
    for i in range(n):
        try:  # one malformed draft (a null where a list belongs) must not cost the shop its profile
            prof, probs = build_profile(b, llm, seed=1000 * i, temperature=0.0 if i == 0 else DRAFT_TEMPERATURE)
            s = repair(prof, b, as_of) if prof and not probs else None
        except Exception as e:  # noqa: BLE001
            prof, probs, s = None, [f"{type(e).__name__}: {e}"], None
        drafts.append((prof, probs))
        if s is not None and s[0] is not None:
            usable.append(s[1])
    if not usable:
        return drafts[0]
    keys = [_vote_key(p) for p in usable]
    best = max(range(len(usable)), key=lambda i: (keys.count(keys[i]), -i))
    return usable[best], []


def build_profile(b: Business, llm, seed: int = 0, temperature: float = 0.0) -> tuple[dict | None, list[str]]:
    msgs = [{"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"# README\n{b.readme.strip()}\n\n# Các bảng\n{schema_summary(b, PROFILE_ROWS)}"}]
    best, best_probs = None, ["không đọc được JSON"]
    for r in range(MAX_ROUNDS):
        reply = llm.complete(msgs, seed=seed + r, temperature=temperature, max_tokens=3000)
        prof = _extract_json(reply)
        prof = normalize_profile(prof, b) if prof else None
        probs = validate_profile(prof, b) if prof else ["không đọc được JSON hồ sơ"]
        if prof and (best is None or len(probs) < len(best_probs)):
            best, best_probs = prof, probs
        if prof and not probs:
            return prof, []
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": "Hồ sơ còn lỗi:\n- " + "\n- ".join(probs) + "\nSửa và trả lại đúng MỘT khối ```json."}]
    return best, best_probs


def _readme_first(b: Business, as_of: date) -> dict | None:
    """The profile read off the README (no LLM), when it validates and the library accepts it."""
    prof = readme_profile(b)
    prof = normalize_profile(prof, b) if prof else None
    if not prof or validate_profile(prof, b):
        return None
    s, prof, _ = repair(prof, b, as_of)  # the data must agree with the profile, or the model gets its turn
    return prof if s is not None else None


def shop_sales(b: Business, llm, cache_file: Path, as_of: date) -> tuple[Sales | None, list[str]]:
    """Profile (cached per shop) -> Sales, or None when the profile does not validate or the library rejects it."""
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        prof, probs = saved["profile"], saved["problems"]
    else:
        # DATAMATE_NO_README=1 (dev only): draft every profile with the model, as for a shop whose README is unfamiliar
        prof = None if __import__("os").environ.get("DATAMATE_NO_README") == "1" else _readme_first(b, as_of)
        probs, source = [], "readme"
        if prof is None:  # README outside the known vocabulary, or its profile does not hold: ask the model
            (prof, probs), source = draft_profiles(b, llm, as_of), "llm"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"profile": prof, "problems": probs, "source": source}, ensure_ascii=False),
                              encoding="utf-8")
    if not prof or probs:
        return None, probs or ["không có hồ sơ"]
    s, _, probs = repair(prof, b, as_of)  # a profile the shop's own data contradicts: router abstains on the shop
    return s, probs
