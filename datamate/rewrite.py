"""LLM as a parser: rewrite a question the router does not understand into one of the router's canonical phrasings.

The rewrite is only used when guards show it asks the same thing: same periods and numbers, no filter word dropped,
no filter value invented, same answer type. The deterministic router then answers it (or declines).
"""
import re
from datetime import date

from datamate.direct import _MORE_VOCAB, _fold, _text, route
from datamate.linking import EntityHit
from datamate.qtype import guess_type
from datamate.sales import Sales
from datamate.unanswerable import question_periods

TEMPLATES = """doanh thu <kỳ>
số đơn <kỳ>
trung bình mỗi đơn <kỳ>
doanh thu <kỳ> tăng hay giảm bao nhiêu % so với tháng trước
doanh thu <kỳ> tăng hay giảm bao nhiêu % so với cùng kỳ năm trước
doanh thu <tháng A> so với <tháng B> tăng hay giảm bao nhiêu %
tỉ lệ huỷ đơn <kỳ>
số đơn bị huỷ <kỳ>
ngày nào doanh thu cao nhất <kỳ>
mặt hàng bán chạy nhất <kỳ>
top <k> mặt hàng bán chạy nhất <kỳ>
doanh thu các đơn trả bằng <tiền mặt | chuyển khoản | ví điện tử | cod | ghi nợ> <kỳ>
doanh thu các đơn trả bằng <hình thức> <kỳ> chiếm bao nhiêu %
doanh thu các đơn trả bằng <hình thức 1> và các đơn trả bằng <hình thức 2> <kỳ> mỗi loại bao nhiêu
doanh thu từ khách nhóm <nhóm khách> <kỳ>
doanh thu nhóm <nhóm hàng> <kỳ>
doanh thu nhóm <nhóm hàng> <kỳ> chiếm bao nhiêu %
doanh thu thuốc kê đơn <kỳ>
doanh thu hàng không kê đơn <kỳ>
doanh thu thuốc có hoạt chất <hoạt chất> <kỳ>
doanh thu <tên mặt hàng> <kỳ>
doanh thu ca sáng <kỳ>
doanh thu ca chiều <kỳ>
số đơn ca chiều <kỳ>
doanh thu ca chiều so với ca sáng <kỳ> chênh bao nhiêu %
doanh thu tháng <m/yyyy>, tháng <m/yyyy> lần lượt là bao nhiêu
tháng nào doanh thu cao nhất trong các tháng <m/yyyy>, <m/yyyy>
doanh thu có tăng liên tục qua các tháng <m/yyyy>, <m/yyyy>, <m/yyyy> không
khách nào chi nhiều tiền nhất <kỳ>
top <k> khách chi nhiều tiền nhất <kỳ>
khách nào mua nhiều đơn nhất <kỳ>
bao nhiêu khách mua từ <n> đơn trở lên <kỳ>
bao nhiêu mặt hàng xuất hiện trong ít nhất <n> đơn <kỳ>
bao nhiêu đơn có doanh thu từ <x> đồng trở lên <kỳ>
bao nhiêu ngày có doanh thu từ <x> đồng trở lên <kỳ>
bán được bao nhiêu <đơn vị> <tên mặt hàng> <kỳ>
bán được bao nhiêu ly size <m | l>, cộng mọi món <kỳ>
tính đến hết <ngày>, khách còn nợ cửa hàng tổng cộng bao nhiêu
tính đến hết <ngày>, có bao nhiêu khách còn nợ cửa hàng
top <k> khách nợ nhiều nhất tính đến hết <ngày>
tính đến hết <ngày>, khách còn nợ bao nhiêu ở nhóm tuổi nợ 0–7 ngày, 8–15 ngày và trên 15 ngày
tính đến hết <ngày>, các khoản nợ quá <n> ngày còn bao nhiêu
<kỳ> cửa hàng thu được bao nhiêu tiền khách trả nợ
<kỳ> khách <tên khách> nợ thêm bao nhiêu và trả nợ được bao nhiêu
tổng tiền nhập hàng <kỳ>
giá nhập bình quân một <đơn vị> <tên mặt hàng> <kỳ>
nhà cung cấp nào nhập nhiều tiền nhất <kỳ>
doanh thu nhân viên mã <mã nhân viên> <kỳ>
nhân viên nào có doanh thu cao nhất <kỳ>
doanh thu các đơn bán qua <zalo oa | điện thoại | tại quầy | shopee | facebook> <kỳ>
doanh thu các đơn bán qua <kênh> <kỳ> chiếm bao nhiêu %
<kỳ> có bao nhiêu đợt giao hàng
có bao nhiêu mặt hàng bị ế, không bán được cái nào <kỳ>
lãi gộp <kỳ>
lãi ròng <tháng>
mặt hàng nào lãi gộp cao nhất <kỳ>
tồn kho <tên mặt hàng> cuối ngày hôm nay là bao nhiêu <đơn vị cơ bản>
tồn kho <tên mặt hàng> cuối ngày hôm nay được mấy <đơn vị lớn> chẵn và mấy <đơn vị cơ bản> lẻ
giá trị hàng tồn kho cuối ngày hôm nay theo giá vốn
giá bán một <đơn vị> <tên mặt hàng> ngày <ngày>
<tên mặt hàng> lên giá <giá> từ ngày <ngày>; so <n> ngày kể từ ngày đó với <n> ngày ngay trước, số <đơn vị> bán ra tăng hay giảm bao nhiêu %"""

SYSTEM = f"""Bạn chuyển câu hỏi của chủ shop thành ĐÚNG MỘT câu theo một trong các mẫu sau (giữ nguyên nghĩa):
{TEMPLATES}

Quy tắc:
- <kỳ>: chép NGUYÊN VĂN cụm thời gian trong câu hỏi (vd "tháng 3/2025", "tuần trước", "hôm qua", "từ đầu tháng này đến hết hôm nay").
- Giữ nguyên mọi con số của câu hỏi (top k, ngưỡng, số đơn). Tên mặt hàng, nhóm, hoạt chất: chép đúng như trong dữ liệu.
- Không thêm điều kiện câu hỏi không có, không bỏ điều kiện câu hỏi có.
- <ngày>: chép nguyên văn ngày trong câu hỏi (vd "ngày 15/03/2025", "hôm nay").
- Câu hỏi không khớp mẫu nào (hạn dùng, lô hàng, lý do trả hàng, đánh giá chủ quan...)
  thì trả lời KHÔNG.
Chỉ trả lời một dòng: "CÂU: <câu theo mẫu>" hoặc "KHÔNG"."""

# words that carry a condition: if the question has one, the rewrite must keep it
_KEEP = ["khach", "nhan vien", "loi", "lai", "von", "chi phi", "ca sang", "ca chieu", "kenh", "no", "nhap", "ton", "gia(?! tri)", "size", "nhom", "hoat chat",
         "ke don", "tra bang", "huy", "tra hang", "giao", "lai", "von", "tet", "le", "si", "online", "zalo"]
_NUMS = re.compile(r"\d[\d.,]*")
_PAY_WORDS = r"\b(thanh toan|tra bang|tien mat|chuyen khoan|vi dien tu|cod|thu ho|ghi no|quet the)\b"
_TEMPLATE_WORDS = set(_fold(re.sub(r"<[^>]*>", " ", TEMPLATES)).split())
_PAY_ONLY = {"tien", "mat", "chuyen", "khoan", "vi", "dien", "tu", "cod", "ghi", "no"} - _MORE_VOCAB


def _numbers(s: str) -> set[str]:
    return {re.sub(r"[.,]", "", n).lstrip("0") or "0" for n in _NUMS.findall(s)}


def _shop_values(sales: Sales, hits: list[EntityHit]) -> str:
    df = sales.df
    parts = []
    if df["payment"].notna().any():
        parts.append("Hình thức thanh toán: " + ", ".join(map(str, df["payment"].dropna().unique()[:10])))
    if hits:
        parts.append("Tên trong dữ liệu khớp câu hỏi: " + ", ".join(h.value for h in hits[:5]))
    return "\n".join(parts)


def _same_question(q: str, r: str, as_of: date, hits: list[EntityHit]) -> bool:
    fq, fr = _text(q), _text(r)
    pq = {p for _, p in question_periods(q, as_of)}
    pr = {p for _, p in question_periods(r, as_of)}
    if pq != pr or _numbers(fq) != _numbers(fr):
        return False
    for w in _KEEP:  # a condition word must survive the rewrite, and the rewrite must not add one
        in_q, in_r = re.search(rf"\b{w}\b", fq), re.search(rf"\b{w}\b", fr)
        if in_q and not in_r:
            return False
        if in_r and not in_q and w not in ("nhom", "tra bang") and not (w == "ke don" and re.search(r"\bdon bac si\b", fq)):
            return False
    if re.search(r"\btra bang\b", fr) and not re.search(_PAY_WORDS, fq):
        return False
    allowed = set(fq.split()) | {t for h in hits for t in _fold(h.value).split()} | _MORE_VOCAB | _TEMPLATE_WORDS
    allowed -= _PAY_ONLY  # payment words only when the question itself has them (checked via fq above)
    allowed |= set(fq.split())
    if any(t not in allowed and not t.isdigit() for t in fr.split()):  # no invented filter values
        return False
    return True


def rewrite(q: str, llm, sales: Sales, hits: list[EntityHit], seed: int = 0) -> str | None:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{_shop_values(sales, hits)}\nCâu hỏi: {q}".strip()}]
    out = llm.complete(msgs, seed=seed, temperature=0.0, max_tokens=120).strip()
    m = re.search(r"CÂU\s*:\s*(.+)", out)
    return m[1].strip().strip('"') if m else None


def answer_by_rewrite(q: str, as_of: date, sales: Sales, llm, hits: list[EntityHit], seed: int = 0):
    """(answer dict | None, rewritten question | None)."""
    r = rewrite(q, llm, sales, hits, seed)
    if not r or not _same_question(q, r, as_of, hits):
        return None, r
    ans = route(r, as_of, sales)
    if ans is None or ans["type"] != guess_type(q):
        return None, r
    return ans, r
