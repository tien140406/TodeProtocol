"""Per-shop sales profile: the LLM maps roles (order id, date, status values, amount...) once per shop; code validates."""
import json
import re

import pandas as pd

from datamate.cleaners import norm_key
from datamate.loader import Business, schema_summary
from datamate.sales import CATEGORIES

MAX_ROUNDS = 3
JOIN_MIN = 0.9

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
  "returns": {"negative_qty": <true nếu dòng trả hàng ghi số lượng âm>, "table": <bảng phiếu trả hàng riêng hoặc null>, "order_id": <cột mã đơn ở bảng đó hoặc null>},
  "customer": null hoặc {"table": ..., "name": <cột tên hoặc mã khách>, "walk_in": [giá trị nghĩa là khách lẻ/vãng lai]},
  "staff":   null hoặc {"table": ..., "name": <cột nhân viên>},
  "payment": null hoặc {"table": ..., "column": <cột hình thức thanh toán>},
  "units":   null hoặc {"table": <bảng quy đổi đơn vị>, "product": <cột tên hàng>, "unit": <cột đơn vị lớn>, "factor": <cột hệ số>}
}
Không có cột mã đơn (sổ ghi mỗi dòng một lần bán) thì "order_id": null. Không có bảng dòng hàng (chỉ có bảng đơn)
thì "lines" là bảng đơn với "product": null, "qty": null, "amount": cột tiền hàng của đơn (chưa VAT, chưa phí giao).
Quy tắc: tên bảng, tên cột phải chép NGUYÊN VĂN từ danh sách. Mọi giá trị trạng thái đã liệt kê phải được xếp vào đúng một nhóm,
chép nguyên văn. Các vai cấp đơn (date, status, customer, staff, payment) chỉ được nằm ở bảng dòng hàng hoặc bảng orders."""


def _col(b: Business, table: str | None, col: str | None, role: str, problems: list[str]):
    if not table or table not in b.tables:
        problems.append(f"{role}: bảng '{table}' không tồn tại")
        return None
    df = b.tables[table].df
    if col not in df.columns:
        problems.append(f"{role}: cột '{col}' không có trong bảng '{table}'")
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
    if st:
        s = _col(b, st.get("table"), st.get("column"), "status", [])
        if s is not None:
            mapped = {norm_key(v) for c in CATEGORIES for v in st.get(c, [])}
            left = [v for v in s.dropna().astype(str).unique() if norm_key(v) not in mapped]
            if left:
                probs.append(f"status: chưa xếp nhóm các giá trị {left[:20]}")
    ret = p.get("returns") or {}
    if ret.get("table"):
        _col(b, ret.get("table"), ret.get("order_id"), "returns.order_id", probs)
    u = p.get("units")
    if u:
        for k in ("product", "unit", "factor"):
            _col(b, u.get("table"), u.get(k), f"units.{k}", probs)
    return probs


ORDER_ROLES = ("date", "status", "customer", "staff", "payment")


def normalize_profile(p: dict, b: Business) -> dict:
    """Fix structure the model gets wrong but code can infer: nested roles, missing orders join."""
    p = json.loads(json.dumps(p))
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
    others = {(p.get(r) or {}).get("table") for r in ORDER_ROLES} - {None, lp.get("table")}
    if len(others) == 1 and lp.get("order_id") and lp.get("table") in b.tables:
        t = others.pop()
        if t in b.tables and (p.get("orders") or {}).get("table") != t:
            ids = set(b.tables[lp["table"]].df[lp["order_id"]].astype(str).str.strip())
            best = max(((c, b.tables[t].df[c].astype(str).str.strip().isin(ids).mean()) for c in b.tables[t].df.columns
                        if c != "_source"), key=lambda x: x[1], default=(None, 0))
            if best[1] >= JOIN_MIN:
                p["orders"] = {"table": t, "order_id": best[0]}
    return p


def _extract_json(reply: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", reply, re.S) or re.search(r"(\{.*\})", reply, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None


def build_profile(b: Business, llm, seed: int = 0) -> tuple[dict | None, list[str]]:
    msgs = [{"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"# README\n{b.readme.strip()}\n\n# Các bảng\n{schema_summary(b)}"}]
    best, best_probs = None, ["không đọc được JSON"]
    for r in range(MAX_ROUNDS):
        reply = llm.complete(msgs, seed=seed + r, temperature=0.0, max_tokens=3000)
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
