"""LLM as a parser: rewrite a question the router does not understand into one of the router's canonical phrasings.

The rewrite is only used when guards show it asks the same thing: same periods and numbers, no filter word dropped,
no filter value invented, same answer type. The deterministic router then answers it (or declines).
"""
import json
import os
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
_UNITS = (r"chai|tuyp|hop|goi|bo|dia|ly|cai|kg|lon|thung|vien|vi|cuon|cay|bao|bich|chiec|phan|to|suat|m3|xe|binh|loc|ong"
          r"|lo|doi|met|tam|bich|hu|can|qua|trai")
_COUNT_Q = rf"\b(bao nhieu|may|so|bn)( \w+)? ({_UNITS})\b(?! tram)"  # 'mấy phần trăm' is a share, not portions
# a condition word the rewrite may add when the question already says it another way
_IMPLIED = {"khach": r"\b(ai|nguoi nao|thang nao|ong nao|ba nao) (mua|chi)\b",
            "ton": r"\b(trong kho|con (lai )?(bao nhieu|may|bn))\b"}
_SHARE_Q = r"%|\b(phan tram|fan tram|t[iy] trong|chiem)\b"
STRUCTURED = os.environ.get("DATAMATE_REWRITE", "structured") == "structured"  # 'free' = model writes the sentence
VOTES = int(os.environ.get("DATAMATE_REWRITE_VOTES", "1"))  # 2 votes scored 0.528 vs 0.537 for 1 on public: off
VOTE_TEMPERATURE = 0.7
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


def guard_reason(q: str, r: str, as_of: date, hits: list[EntityHit]) -> str | None:
    """Why the rewrite `r` is not the question `q` (None when it is): the rule that refused it."""
    fq, fr = _text(q), _text(r)
    pq = {p for _, p in question_periods(q, as_of)}
    pr = {p for _, p in question_periods(r, as_of)}
    if pq != pr:
        return "periods"
    if _numbers(fq) != _numbers(fr):
        return "numbers"
    for w in _KEEP:  # a condition word must survive the rewrite, and the rewrite must not add one
        in_q, in_r = re.search(rf"\b{w}\b", fq), re.search(rf"\b{w}\b", fr)
        if in_q and not in_r:
            return f"keep_lost:{w}"
        if in_r and not in_q and w not in ("nhom", "tra bang") and not (w == "ke don" and re.search(r"\bdon bac si\b", fq)) \
                and not (w in _IMPLIED and re.search(_IMPLIED[w], fq)):
            return f"keep_added:{w}"
    if re.search(r"\btra bang\b", fr) and not re.search(_PAY_WORDS, fq):
        return "pay"
    if re.search(_COUNT_Q, fq) and not re.search(_COUNT_Q, fr):
        return "count"  # 'bán được bao nhiêu chai X' asks a quantity, never revenue
    if bool(re.search(_SHARE_Q, fq)) != bool(re.search(_SHARE_Q, fr)):
        return "share"  # a share/percent question must stay one (and the other way round)
    allowed = set(fq.split()) | {t for h in hits for t in _fold(h.value).split()} | _MORE_VOCAB | _TEMPLATE_WORDS
    allowed -= _PAY_ONLY  # payment words only when the question itself has them (checked via fq above)
    allowed |= set(fq.split())
    if any(t not in allowed and not t.isdigit() for t in fr.split()):  # no invented filter values
        return "tokens"
    return None


def _same_question(q: str, r: str, as_of: date, hits: list[EntityHit]) -> bool:
    return guard_reason(q, r, as_of, hits) is None


def rewrite(q: str, llm, sales: Sales, hits: list[EntityHit], seed: int = 0) -> str | None:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{_shop_values(sales, hits)}\nCâu hỏi: {q}".strip()}]
    out = llm.complete(msgs, seed=seed, temperature=0.0, max_tokens=120).strip()
    m = re.search(r"CÂU\s*:\s*(.+)", out)
    return m[1].strip().strip('"') if m else None


# ---- structured parse: the model picks a template and fills its slots; code renders the sentence ----
_LINES = [t for t in TEMPLATES.splitlines() if t.strip()]
_SLOT = re.compile(r"<[^>]+>")

# invented questions (not from any test set) showing the JSON format
_EXAMPLES = [
    ("hqua quán thu đc bn tiền vậy", "doanh thu <kỳ>", {"<kỳ>": "hôm qua"}),
    ("top 3 món bán chạy tuần rồi là gì", "top <k> mặt hàng bán chạy nhất <kỳ>", {"<k>": "3", "<kỳ>": "tuần rồi"}),
    ("đơn trả bằng ck tháng 4/2025 chiếm mấy % doanh thu",
     "doanh thu các đơn trả bằng <hình thức> <kỳ> chiếm bao nhiêu %", {"<hình thức>": "chuyển khoản", "<kỳ>": "tháng 4/2025"}),
    ("tới hết ngày 15/05/2026 khách còn thiếu tổng bn", "tính đến hết <ngày>, khách còn nợ cửa hàng tổng cộng bao nhiêu",
     {"<ngày>": "ngày 15/05/2026"}),
    ("thằng nào mua nhiều tiền nhất tháng 2/2026", "khách nào chi nhiều tiền nhất <kỳ>", {"<kỳ>": "tháng 2/2026"}),
    ("nhân viên có lương bao nhiêu", None, {}),
]


def _structured_prompt() -> str:
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(_LINES, 1))
    shots = []
    for q, t, slots in _EXAMPLES:
        if t is None:
            shots.append(f'Câu hỏi: {q}\n{{"mau": 0}}')
        elif t in _LINES:
            shots.append(f'Câu hỏi: {q}\n{json.dumps({"mau": _LINES.index(t) + 1, "o": slots}, ensure_ascii=False)}')
    return (f"""Bạn đọc câu hỏi của chủ shop và chọn ĐÚNG MỘT mẫu cùng nghĩa trong danh sách, rồi điền các ô <...> của mẫu.
{numbered}

Quy tắc:
- <kỳ>, <ngày>, <tháng ...>: chép NGUYÊN VĂN cụm thời gian của câu hỏi.
- Ô có các lựa chọn dạng <a | b | c>: chọn đúng một lựa chọn. Số (k, n, x, giá): chép đúng số trong câu hỏi.
- Tên mặt hàng, nhóm, hoạt chất, khách, nhân viên: chép đúng tên trong dữ liệu.
- Không mẫu nào cùng nghĩa (thiếu điều kiện, thêm điều kiện, hỏi điều khác) thì trả {{"mau": 0}}.
Chỉ trả về MỘT JSON: {{"mau": <số thứ tự>, "o": {{"<ô>": "<giá trị>", ...}}}}.

Ví dụ:
""" + "\n\n".join(shots))


def render(template_no: int, slots: dict) -> str | None:
    """Fill a template with the model's slot values; None when a slot is missing or a choice is not offered."""
    if not 1 <= template_no <= len(_LINES):
        return None
    t = _LINES[template_no - 1]
    out = t
    for ph in _SLOT.findall(t):
        v = str(slots.get(ph, "")).strip()
        if not v:
            return None
        if "|" in ph and _fold(v) not in {_fold(o) for o in ph[1:-1].split("|")}:
            return None  # a choice that the template does not offer
        out = out.replace(ph, v, 1)
    return out


def parse(q: str, llm, sales: Sales, hits: list[EntityHit], seed: int = 0, temperature: float = 0.0) -> str | None:
    msgs = [{"role": "system", "content": _structured_prompt()},
            {"role": "user", "content": f"{_shop_values(sales, hits)}\nCâu hỏi: {q}".strip()}]
    out = llm.complete(msgs, seed=seed, temperature=temperature, max_tokens=160)
    m = re.search(r"\{.*\}", out, re.S)
    try:
        j = json.loads(m[0]) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(j, dict) or not int(j.get("mau") or 0):
        return None
    return render(int(j["mau"]), j.get("o") or {})


def _one(q: str, as_of: date, sales: Sales, llm, hits: list[EntityHit], seed: int, temperature: float):
    r = parse(q, llm, sales, hits, seed, temperature) if STRUCTURED else rewrite(q, llm, sales, hits, seed)
    if not r or not _same_question(q, r, as_of, hits):
        return None, r
    ans = route(r, as_of, sales)
    if ans is None or ans["type"] != guess_type(q):
        return None, r
    return ans, r


def rewrite_answers(q: str, as_of: date, sales: Sales, llm, hits: list[EntityHit], seed: int = 0, votes: int = 1):
    """[(answer | None, rewritten)] per vote: the first greedy, the others sampled (VOTE_TEMPERATURE, fixed seeds)."""
    return [_one(q, as_of, sales, llm, hits, seed + i, 0.0 if i == 0 else VOTE_TEMPERATURE) for i in range(votes)]


def agreed(outs: list) -> dict | None:
    """The answer every vote gave, or None (one disagreeing or failing vote is enough to abstain)."""
    first = outs[0][0]
    return first if first is not None and all(a == first for a, _ in outs) else None


def answer_by_rewrite(q: str, as_of: date, sales: Sales, llm, hits: list[EntityHit], seed: int = 0):
    """(answer dict | None, rewritten question | None); with DATAMATE_REWRITE_VOTES > 1 the votes must agree."""
    outs = rewrite_answers(q, as_of, sales, llm, hits, seed, VOTES)
    return agreed(outs), outs[0][1]
