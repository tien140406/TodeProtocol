"""Prompt construction. The system message depends only on the rulebook, so vLLM prefix caching reuses it."""
from datetime import date

import re

import pandas as pd

from datamate.rules import relevant
from datamate.linking import EntityHit, normalize_question, shop_words
from datamate.cleaners import norm_key
from datamate.loader import Business, schema_summary
from datamate.unanswerable import question_periods
from datamate.vnlang import unknown_words

CONTRACT = """# Cách trả lời
Viết đúng MỘT khối ```python, không giải thích trước hay sau khối code. Khối đó chứa hàm:

def answer(tables, periods, as_of):
    # PLAN: <các bước tính, 1-3 dòng>
    # RULES APPLIED: <mục rulebook áp dụng, vd §1 bỏ cả đơn huỷ/trả; §2 tuần bắt đầu thứ Hai>
    # PERIOD: <kỳ dùng, đúng ngày đã tính sẵn>
    # FILTERS: <bảng, cột và giá trị lọc nguyên văn>
    # EXPECTED TYPE: <type>
    ...
    return {"type": <type>, "value": <giá trị>}

Giữ 5 dòng comment đầu hàm như trên; trong thân hàm có thể comment ngắn từng bước.

- `tables`: dict tên bảng -> pandas DataFrame đã làm sạch (cột ngày là datetime64, cột tiền/số là số). Dùng đúng tên bảng, tên cột như mô tả.
- `as_of`: datetime.date, là "hôm nay" của câu hỏi.
- `periods`: hàm thời gian theo rulebook, mỗi hàm trả (start, end) kiểu date, gồm cả hai đầu:
  day(d), yesterday(as_of), last_n_days(as_of, n), this_week(as_of), last_week(as_of), month(y, m), this_month(as_of),
  prev_month_same_days(as_of), month_no_year(m, as_of) -> năm, quarter(y, q), quarter_no_year(q, as_of) -> năm, ytd(as_of),
  tet(lunar_year), before_tet(lunar_year), shift_year((start, end)), clip_to_data((start, end), data_start, data_end).
- `type` là một trong: number, percent, string, date, boolean, list, table, unanswerable.
  - number: số; tiền là số nguyên VND. percent: SỐ PHẦN TRĂM (12,4% -> 12.4, không phải 0.124).
  - string: tên lấy nguyên văn từ dữ liệu. date: "YYYY-MM-DD", câu hỏi theo tháng thì "YYYY-MM".
  - list: list Python theo đúng thứ tự câu hỏi/rulebook. table: DataFrame, cột đầu là tên đối tượng, các cột sau theo thứ tự câu hỏi.
  - unanswerable: {"type": "unanswerable", "value": "<lý do>"} khi dữ liệu không ghi loại thông tin cần, hoặc kỳ hỏi nằm hoàn toàn ngoài khoảng ngày có dữ liệu.
- Bản ghi có ngày sau `as_of` coi như chưa xảy ra (trừ trạng thái huỷ/trả của đơn).
- Đơn tính doanh thu: bỏ cả đơn nếu có bất kỳ dòng nào của đơn mang trạng thái huỷ hoặc trả/đổi trả (kể cả trả một phần): tìm các mã đơn đó trước, rồi loại mọi dòng của chúng (không chỉ loại riêng dòng trả). Đối chiếu đủ các giá trị trạng thái liệt kê trong bảng.
- Khách lẻ (vãng lai, "kl", "khách lẻ", để trống) không phải là một khách: không xếp hạng, không đếm khi hỏi về khách.
- Ô trống ở các dòng sau của cùng một đơn mang giá trị của dòng đầu đơn (ffill theo mã đơn). Hai dòng giống hệt nhau của cùng một đơn chỉ tính một lần.
- So sánh tên không phân biệt hoa thường, dấu câu; khớp mã nếu có.
- KHÔNG tự làm tròn bằng int() hay round(): trả nguyên số tính được, hệ thống làm tròn đúng rulebook (tiền về đồng, phần trăm 2 chữ số).
- Đếm đơn là đếm mã đơn khác nhau (nunique), không đếm số dòng. "Từ N đơn trở lên" so số đơn khác nhau >= N.
- Mỗi hàm periods trả MỘT CẶP ngày: s, e = periods.yesterday(as_of), rồi lọc (df[c].dt.date >= s) & (df[c].dt.date <= e); không so df[c].dt.date == periods.yesterday(as_of). Nếu prompt đã ghi sẵn kỳ thời gian thì dùng đúng các ngày đó.
- So giá trị chữ (trạng thái, hình thức thanh toán, nhóm...) đúng nguyên văn như danh sách giá trị đã liệt kê của cột; không tự bỏ dấu, không tự đổi chữ.
- Cột ngày là datetime64: so với `date` thì dùng df[c].dt.date (ví dụ df[c].dt.date == as_of, (df[c].dt.date >= s) & (df[c].dt.date <= e)); không so trực tiếp df[c] == as_of.
- Lọc dòng bằng df[mask1 & mask2] (không viết df[mask1] & mask2); không apply/iterrows theo dòng — bảng có thể hàng trăm nghìn dòng.
- Có sẵn hàm sql("select ... from \"TenBang\"") chạy DuckDB trên các bảng trên, trả DataFrame; tên bảng, tên cột đặt trong ngoặc kép. Nên dùng cho phép nối (join) hoặc gom nhóm trên bảng lớn.
- Chỉ dùng pandas, numpy, datetime, re, sql() và biến `sales` (khi phần "Thư viện sales" có mặt). Không đọc file, không in, không gọi mạng.
"""


def system_prompt(rulebook: str) -> str:
    return ("Bạn là trợ lý phân tích dữ liệu bán hàng cho tiểu thương Việt Nam. Bạn trả lời câu hỏi bằng cách viết code pandas "
            "tính đúng theo rulebook dưới đây.\n\n" + rulebook.strip() + "\n\n" + CONTRACT)


SALES_DOC = """# Thư viện sales (đã áp dụng rulebook: bỏ cả đơn huỷ/trả, ffill ô trống theo đơn, bỏ dòng trùng, quy đổi đơn vị; chỉ tính đến as_of)
Biến toàn cục `sales` dùng được trong answer(). Câu hỏi về doanh thu, số đơn, số lượng bán, khách, nhân viên, thanh toán:
DÙNG `sales` thay vì tự lọc trạng thái/đơn trả từ bảng gốc. s=None nghĩa là từ đầu dữ liệu.
- sales.valid(s, e, product=None, catalog=None) -> DataFrame các dòng hàng TÍNH DOANH THU đặt trong kỳ. Cột: {cols}
  (qty theo đơn vị của dòng, base_qty quy về đơn vị cơ bản, amount = thành tiền dòng; customer đã gộp các cách viết,
  để trống ở đơn khách lẻ nên groupby('customer') tự bỏ khách lẻ).
  product="tên hoặc mã hàng": chỉ giữ mặt hàng đó (không phân biệt hoa thường, dấu cách, dấu câu).
  catalog="TênBảng": nối thêm mọi cột của bảng danh mục (nhóm hàng, hoạt chất, kê đơn...) vào từng dòng, tự tìm cột khớp mã/tên.
- sales.match(series, "giá trị") -> mask True/False so khớp không phân biệt hoa thường, dấu cách, dấu câu. Ví dụ:
  s, e = periods.month(2025, 10); v = sales.valid(s, e, catalog="DanhMuc"); v = v[sales.match(v["Nhóm hàng"], "cà phê")]
- sales.orders(s, e) -> mỗi đơn đặt trong kỳ một dòng, MỌI trạng thái. Cột: order, date, day, customer, walk_in, staff,
  payment, status ('completed' | 'cancelled' | 'returned' | 'shipping'), amount (tổng thành tiền dòng).
- Các hàm trả SỐ (không phải DataFrame): sales.revenue(s, e) -> int VND, sales.order_count(s, e) -> int,
  sales.avg_order_value(s, e) -> int, sales.qty(s, e, product=None) -> số lượng đơn vị cơ bản, sales.cancelled_count(s, e) -> int,
  sales.cancel_rate(s, e) -> số phần trăm, sales.growth((s1, e1), (s0, e0)) -> số phần trăm kỳ 1 so với kỳ 0.
- sales.best_sellers(s, e, k) -> list k tên hàng; sales.revenue_by(kind, s, e) -> dict {{khoá: doanh thu}},
  kind là 'day' | 'month' | 'customer' (đã bỏ khách lẻ) | 'staff' | 'payment' | 'product'.
- Lọc theo nhóm hàng, hoạt chất, danh mục...: nối sales.valid(s, e) với bảng danh mục qua cột `code` hoặc `product`.
{missing}"""


def sales_doc(sales) -> str:
    df = sales.df
    have = [c for c in ("order", "date", "day", "product", "code", "qty", "base_qty", "amount", "customer", "walk_in",
                        "staff", "payment", "channel", "status") if df[c].notna().any()
            and (sales.has_lines or c not in ("qty", "base_qty"))]
    gone = [c for c in ("product", "customer", "staff", "payment") if c not in have]
    missing = f"Shop không ghi: {', '.join(gone)} (các cột này rỗng trong sales; tìm ở bảng gốc nếu cần)." if gone else ""
    cats = catalogs(sales)
    if cats:  # size, milk stage, brand...: questions filter on them, and the join is easy to get wrong by hand
        missing += "\nBảng danh mục nối sẵn được với dòng bán (sales.valid(s, e, catalog=\"Tên\") thêm các cột này vào từng dòng):\n" + \
            "\n".join(f"- `{t}`: {', '.join(f'`{c}`' for c in cols)}" for t, cols in cats.items())
    return SALES_DOC.format(cols=", ".join(have), missing=missing).strip()


# people, suppliers, branches, stock and lot books join on a shared id column but are no product list
_NOT_CATALOG = re.compile(r"khach|cung cap|ncc|chi nhanh|nhan vien|nhap|lo hang|ton kho|tonkho|\blo\b|kho\b")


def catalogs(sales) -> dict[str, list[str]]:
    """Tables sales.valid(..., catalog=) can join to the sales lines, with their columns (computed once per shop)."""
    cache = sales.__dict__.setdefault("_shared", {})
    if "catalogs" not in cache:
        out, sample = {}, sales.df.head(500)
        for name, df in sales._tables.items():
            # a product list: no dates (purchases, lots, price history have them), and it names most items sold
            if name == sales._lines_table or len(df) > 20000 or len(df.columns) < 3 or _NOT_CATALOG.search(norm_key(name).replace("_", " ")) \
                    or any(pd.api.types.is_datetime64_any_dtype(df[c]) for c in df.columns):
                continue
            try:
                joined = sales.with_catalog(sample, name)
            except Exception:  # noqa: BLE001 - not a product table
                continue
            new = [c for c in df.columns if c != "_source" and c not in sample.columns]
            if not new or joined[new].notna().any(axis=1).mean() < 0.5:
                continue
            out[name] = [c for c in df.columns if c != "_source"][:15]
        cache["catalogs"] = out
    return cache["catalogs"]


def build_messages(question: str, as_of: date, b: Business, rulebook: str, fewshots: list[dict],
                   hits: list[EntityHit], flags: list[str], expected_type: str | None = None, sales=None) -> list[dict]:
    parts = [f"# README của shop\n{b.readme.strip()}",
             f"# Các bảng (đã làm sạch)\nDữ liệu từ {b.data_start} đến {b.data_end}.\n{schema_summary(b)}"]
    if sales is not None:
        parts.append(sales_doc(sales))
    if hits:
        parts.append("# Tên trong dữ liệu khớp với câu hỏi\n" + "\n".join(
            f"- `{h.value}` (bảng `{h.table}`, cột `{h.column}`, điểm {h.score:.0f})"
            + (f"; cũng có ở {', '.join(f'`{a}`' for a in h.also)}" if getattr(h, "also", None) else "") for h in hits))
    if flags:
        parts.append("# Cảnh báo từ luật\n" + ", ".join(flags))
    for fs in fewshots:
        parts.append(f"# Ví dụ (shop khác)\nCâu hỏi: {fs['question']}\n```python\n{fs['code']}\n```")
    norm = normalize_question(question, keep=shop_words(b))
    odd = unknown_words(question, keep=shop_words(b))
    hint = f"\n(đọc là: {norm})" if norm != question.lower().strip() else ""
    if odd:
        hint += f"\nTừ chưa nhận ra: {', '.join(odd)} (có thể là viết tắt/teencode hoặc tên riêng; tự suy ra từ ngữ cảnh)"
    if expected_type:
        hint += f"\nKiểu đáp án dự kiến: {expected_type} (đổi nếu câu hỏi rõ ràng cần kiểu khác)"
    touched = relevant(question, rulebook)
    if touched:  # the rulebook sits far up in the system message: its rows on this question are repeated next to it
        parts.append("# Luật rulebook liên quan tới câu hỏi (chép nguyên văn, áp dụng đúng)\n" + "\n".join(
            f"- **{t}**: {d}" for t, d in touched))
    resolved = question_periods(question, as_of)
    if resolved:
        hint += "\nKỳ thời gian đã tính sẵn theo rulebook (gồm cả hai đầu, dùng đúng các ngày này):\n" + "\n".join(
            f"- {lbl}: {s.isoformat() if s else 'từ đầu dữ liệu'} .. {e.isoformat()}" for lbl, (s, e) in resolved)
    parts.append(f"# Câu hỏi\nHôm nay (as_of): {as_of.isoformat()}\n{question}{hint}")
    return [{"role": "system", "content": system_prompt(rulebook)}, {"role": "user", "content": "\n\n".join(parts)}]
