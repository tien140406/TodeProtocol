"""Prompt construction. The system message depends only on the rulebook, so vLLM prefix caching reuses it."""
from datetime import date, timedelta

from datamate.linking import EntityHit, normalize_question, shop_words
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


# rulebook helpers the shop's data supports (shown only when the shop has them; each is already exact to the rulebook)
_EXTRA = [
    (lambda s: s.debt is not None,
     "- Công nợ (§4): d = sales.debt; d.total_owed(x, min_age=None) -> tổng nợ còn lại hết ngày x (min_age=N: chỉ khoản quá N "
     "ngày); d.aging(x) -> [nợ 0–7 ngày, 8–15 ngày, trên 15 ngày]; d.by_customer(x) -> Series nợ theo mã khách (đã bỏ khách "
     "lẻ; tên ở d.o['customer']); d.added(s, e, customer_id=None) / d.collected(s, e, customer_id=None) -> nợ thêm / thu nợ "
     "trong kỳ. LookupError nghĩa là dữ liệu không đủ để trả lời ngày/kỳ đó."),
    (lambda s: s.imports is not None,
     "- Nhập hàng (§5): sales.imports.spent(s, e) -> tiền nhập trong kỳ; sales.imports.avg_price(s, e, product, unit) -> giá "
     "nhập bình quân một đơn vị; sales.imports.top_supplier(s, e) -> nhà cung cấp nhập nhiều tiền nhất."),
    (lambda s: s.stock is not None,
     "- Tồn kho (§5): sales.stock.left_at(product, x) -> tồn hết ngày x theo đơn vị cơ bản; sales.stock.units(product) -> "
     "{đơn vị: hệ số}; sales.stock.value(x) -> giá trị tồn theo giá vốn."),
    (lambda s: s._line_cost() is not None,
     "- Lãi (§5): sales.gross_profit(s, e, by_product=False) -> lãi gộp (by_product=True: theo mặt hàng); "
     "sales.expenses(s, e) -> chi phí vận hành trong kỳ (lãi ròng = lãi gộp - chi phí)."),
    (lambda s: bool(s.base_units()),
     "- Đơn vị (§3): sales.base_units() -> {mặt hàng: đơn vị cơ bản}; 'bán được bao nhiêu <đơn vị>' = tổng base_qty của "
     "các mặt hàng có đơn vị cơ bản đó."),
    (lambda s: s.df["hour"].notna().any(),
     "- Giờ: cột hour trong sales.valid() / sales.orders() là giờ tạo đơn (ca sáng 6–13 giờ, ca chiều 14–21 giờ)."),
]


def sales_doc(sales) -> str:
    df = sales.df
    have = [c for c in ("order", "date", "day", "product", "code", "qty", "base_qty", "amount", "customer", "walk_in",
                        "staff", "payment", "channel", "status") if df[c].notna().any()
            and (sales.has_lines or c not in ("qty", "base_qty"))]
    gone = [c for c in ("product", "customer", "staff", "payment") if c not in have]
    missing = f"Shop không ghi: {', '.join(gone)} (các cột này rỗng trong sales; tìm ở bảng gốc nếu cần)." if gone else ""
    extra = []
    for ok, line in _EXTRA:
        try:
            if ok(sales):
                extra.append(line)
        except Exception:  # a helper that cannot be built for this shop is simply not offered
            pass
    return SALES_DOC.format(cols=", ".join(have), missing=missing).strip() + ("\n" + "\n".join(extra) if extra else "")


def date_anchors(as_of: date) -> str:
    """Relative periods worked out for the model (inclusive ends, rulebook §2), for questions the rules did not resolve."""
    mon = as_of - timedelta(days=as_of.weekday())
    m1 = as_of.replace(day=1)
    pm_end = m1 - timedelta(days=1)
    pm1 = pm_end.replace(day=1)
    q1 = date(as_of.year, 3 * ((as_of.month - 1) // 3) + 1, 1)
    return "\n".join([
        f"- hôm nay {as_of} ({['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN'][as_of.weekday()]}); hôm qua {as_of - timedelta(days=1)}",
        f"- tuần này {mon} .. {as_of}; tuần trước {mon - timedelta(days=7)} .. {mon - timedelta(days=1)}",
        f"- tháng này {m1} .. {as_of}; tháng trước {pm1} .. {pm_end} "
        f"(so cùng số ngày: {pm1} .. {pm1.replace(day=min(as_of.day, pm_end.day))})",
        f"- quý này {q1} .. {as_of}; từ đầu năm {as_of.replace(month=1, day=1)} .. {as_of}",
        f"- 7 ngày gần nhất {as_of - timedelta(days=6)} .. {as_of}; 30 ngày gần nhất {as_of - timedelta(days=29)} .. {as_of}",
    ])


def build_messages(question: str, as_of: date, b: Business, rulebook: str, fewshots: list[dict],
                   hits: list[EntityHit], flags: list[str], expected_type: str | None = None, sales=None) -> list[dict]:
    parts = [f"# README của shop\n{b.readme.strip()}",
             f"# Các bảng (đã làm sạch)\nDữ liệu từ {b.data_start} đến {b.data_end}.\n"
             f"{schema_summary(b, n_rows=1 if sales is not None else 3)}"]  # with sales the raw tables are a fallback
    if sales is not None:
        parts.append(sales_doc(sales))
    if hits:
        parts.append("# Tên trong dữ liệu khớp với câu hỏi\n" + "\n".join(
            f"- `{h.value}` (bảng `{h.table}`, cột `{h.column}`, điểm {h.score:.0f})" for h in hits))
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
    hint += "\nMốc thời gian (gồm cả hai đầu):\n" + date_anchors(as_of)
    resolved = question_periods(question, as_of)
    if resolved:
        hint += "\nKỳ thời gian đã tính sẵn theo rulebook (gồm cả hai đầu, dùng đúng các ngày này):\n" + "\n".join(
            f"- {lbl}: {s.isoformat() if s else 'từ đầu dữ liệu'} .. {e.isoformat()}" for lbl, (s, e) in resolved)
    parts.append(f"# Câu hỏi\nHôm nay (as_of): {as_of.isoformat()}\n{question}{hint}")
    return [{"role": "system", "content": system_prompt(rulebook)}, {"role": "user", "content": "\n\n".join(parts)}]
