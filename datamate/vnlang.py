"""Vietnamese question normalization: raw-telex decoding, abbreviations/teencode, English shop words.

Built from the 3000 train questions only (never from test questions).
"""
import re
import unicodedata

_TONE = {"s": "́", "f": "̀", "r": "̉", "x": "̃", "j": "̣"}
_MARKS = [("dd", "đ"), ("uwow", "ươ"), ("uow", "ươ"), ("aa", "â"), ("aw", "ă"), ("ee", "ê"), ("oo", "ô"),
          ("ow", "ơ"), ("uw", "ư")]
_ONSETS = ("ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr", "b", "c", "d", "đ", "g", "h", "k",
           "l", "m", "n", "p", "r", "s", "t", "v", "x")
_FINALS = ("ch", "ng", "nh", "c", "m", "n", "p", "t", "")
_CLUSTERS = set("a ă â e ê i o ô ơ u ư y ai ao au ay âu ây eo êu ia iê iu oa oă oe oi ôi ơi ua uâ uê ui uô uơ uy "
                "ưa ưi ươ ưu yê iêu oai oao oay oeo uây uôi ươi ươu uyê yêu uya".split())
_HAT = "ăâêôơư"
_VOW = "aăâeêioôơuưy"
# tone-only telex ("bans") also hits real non-Vietnamese words; these occur in product names
_STOP = {"gas", "max", "plus", "kids", "fix", "box", "mix", "tax", "fax", "six", "bus", "yes", "cost", "aa", "air"}


def _split(s: str):
    on = next((o for o in _ONSETS if s.startswith(o) and len(s) > len(o) and s[len(o)] in _VOW), "")
    rest = s[len(on):]
    fin = next((f for f in _FINALS if f and rest.endswith(f)), "")
    nucleus = rest[: len(rest) - len(fin)]
    return on, nucleus, fin


def _place_tone(nucleus: str, fin: str) -> int:
    hats = [i for i, c in enumerate(nucleus) if c in _HAT]
    if hats:
        return hats[-1]
    if fin or len(nucleus) == 1:
        return len(nucleus) - 1
    if nucleus in ("oa", "oe", "uy", "uê"):
        return 1
    return 1 if len(nucleus) == 3 else 0


def telex_decode(token: str) -> str | None:
    """'dduwowcj' -> 'được'; None when the token is not raw telex for a Vietnamese syllable."""
    t = token.lower()
    if not (t.isascii() and t.isalpha()) or len(t) < 2 or t in _STOP:
        return None
    tone = None
    if t[-1] in _TONE and any(c in "aeiouy" for c in t[:-1]):
        tone, t = t[-1], t[:-1]
    s = t
    for a, b in _MARKS:
        s = s.replace(a, b)
    if tone is None and s == t:
        return None  # plain ascii word: already readable (unaccented Vietnamese, brand, unit)
    on, nucleus, fin = _split(s)
    if not nucleus or nucleus not in _CLUSTERS or on + nucleus + fin != s:
        return None
    if tone:
        i = _place_tone(nucleus, fin)
        nucleus = nucleus[: i + 1] + _TONE[tone] + nucleus[i + 1:]
    return unicodedata.normalize("NFC", on + nucleus + fin)


_ABBR = [(re.compile(p), r) for p, r in [
    (r"\bdthu\b", "doanh thu"), (r"\bsl\b", "số lượng"), (r"\bsp\b", "sản phẩm"), (r"\bnv\b", "nhân viên"),
    (r"\b(bn|bnhiu|bnhieu|bao nhiu|bao nhiêu)\b", "bao nhiêu"), (r"(?<!bao )\bnhiêu\b", "bao nhiêu"),
    (r"\b(đc|dc|đươc)\b", "được"), (r"\btrc\b", "trước"), (r"\bvs\b", "với"), (r"\bz\b", "vậy"),
    (r"\bj\b", "gì"), (r"\br\b", "rồi"), (r"\b(ko|k|hok|hông|khum)\b(?! ?\d)", "không"),
    (r"\bth\b(?= (truoc|trước|nay|này|sau|roi|rồi|\d))", "tháng"),
    (r"\bnhìu\b", "nhiều"), (r"\bnhiu\b(?= (nhất|nhat|nhứt|hơn|hon|lắm|lam|quá))", "nhiều"), (r"\bnhiu\b", "nhiêu"),
    (r"\b(cất hàng|cat hang)\b", "nhập hàng"), (r"\b(hnay|bữa nay|bua nay)\b", "hôm nay"),
    (r"\b(hqua|bữa qua|bua qua|hôm wa|hom wa|bữa wa|bua wa)\b", "hôm qua"), (r"\bntn\b", "như thế nào"),
    (r"\btm\b", "tiền mặt"), (r"\bck\b", "chuyển khoản"),
    (r"\btotal\b", "tổng"), (r"\brevenue\b", "doanh thu"), (r"\b(bill|bills)\b", "đơn"),
    (r"\bbest seller\b", "bán chạy nhất"),
    # shop abbreviations (general Vietnamese retail usage)
    (r"\b(đh|dh)\b", "đơn hàng"), (r"\b(hđ|hd)\b", "hoá đơn"), (r"\bncc\b", "nhà cung cấp"), (r"\btb\b", "trung bình"),
    (r"\b(slg|sluong|soluong)\b", "số lượng"), (r"\b(đvt|dvt)\b", "đơn vị tính"), (r"\bgtri\b", "giá trị"),
    (r"\b(dt|đt)\b(?= (tháng|thang|hôm|hom|tuần|tuan|quý|quy|năm|nam|ngày|ngay|của|cua|các|cac|từ|tu|cả|ca)\b)",
     "doanh thu"), (r"\btổng (dt|đt)\b", "tổng doanh thu"),
    (r"\bkh\b(?= (nào|nao|lẻ|le|mua|quen|thân|than|sỉ|si|vip|hàng|hang|nợ|no|còn|con)\b)", "khách"),
    # accounting abbreviations (user-supplied finance term list, the shop-relevant unambiguous ones)
    # (?<![\w-]) / (?![\w-]): not inside a product code such as 'HTK-01' or 'GP-129JXK'
    *[(rf"(?<![\w-]){a}(?![\w-])", b) for a, b in [
        ("lng", "lợi nhuận gộp"), ("lnst", "lợi nhuận sau thuế"), ("lntt", "lợi nhuận trước thuế"),
        ("gvhb", "giá vốn hàng bán"), ("htk", "hàng tồn kho"), ("dtt", "doanh thu thuần"), ("cpbh", "chi phí bán hàng"),
        ("ptkh", "phải thu khách hàng"), ("ptnb", "phải trả người bán"), ("gtgt", "vat")]],
    (r"\bln\b(?= (gộp|gop|ròng|rong|tháng|thang|tuần|tuan|quý|quy|năm|nam|hôm|hom|của|cua|bao|bn)\b)", "lợi nhuận"),
    (r"\bcp\b(?= (tháng|thang|nhập|nhap|ship|vận|van|điện|dien|nước|nuoc|mặt|mat|thuê|thue|bán|ban|quản|quan)\b)",
     "chi phí"), (r"\btổng cp\b", "tổng chi phí"),
    (r"(?<=\d) ?(trđ|tr đ)(?!\w)", " triệu"),
    # '2 củ' = 2 triệu, '2 tỏi' = 2 tỷ, but '2 củ hành' is a count: only at the end or before a closing word
    (r"(?<=\d) ?củ(?=$|[^\w ]| (trở|tro|thì|thi|không|ko|là|la|nha|vậy|vay|ạ|á|rồi|roi)\b)", " triệu"),
    (r"(?<=\d) ?tỏi(?=$|[^\w ]| (trở|tro|thì|thi|không|ko|là|la|nha|vậy|vay|ạ|á|rồi|roi)\b)", " tỷ"),
    # everyday teencode
    (r"\b(mik|mk|mjk|mềnh)\b", "mình"), (r"\b(trog|trg|trog)\b", "trong"), (r"\bcko\b", "cho"), (r"\bkua\b", "của"),
    (r"\bkon\b", "còn"), (r"\b(jum|zum|dùm)\b", "giùm"), (r"\b(jup|júp)\b", "giúp"), (r"\btih\b", "tính"),
    (r"\b(nhut|nhứt)\b", "nhất"), (r"\b(bit|bik|bít)\b", "biết"), (r"\bhum\b(?= (nay|qua|trước|truoc)\b)", "hôm"),
    (r"\b(zô|dzô|zo|dzo)\b", "vô"), (r"\b(zậy|dzậy|zay)\b", "vậy"), (r"\bthui\b", "thôi"), (r"\blun\b", "luôn"),
    (r"\bms\b", "mới"), (r"\bmún\b", "muốn"), (r"\bđag\b", "đang"), (r"\blm\b", "làm"), (r"\bng\b(?= (mua|bán|ban)\b)", "người"),
    (r"\b(wán|wan)\b", "quán"), (r"\bwá\b", "quá"),
    (r"\b(tháng|hôm|tuần|năm|bữa|đơn|lần|kỳ|quý) ni\b", r"\1 này"),
]]
_TOKEN = re.compile(r"[^\W\d_]+")


_DATES = [  # other ways people write dates -> d/m/yyyy, m/yyyy, 'tháng m/yyyy'
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), r"\3/\2/\1"),
    (re.compile(r"\b(\d{1,2})[-.](\d{1,2})[-.](\d{4})\b"), r"\1/\2/\3"),
    (re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/([2-3]\d)(?![\d/])"), r"\1/\2/20\3"),
    (re.compile(r"\b(\d{4})-(\d{1,2})\b(?!-)"), r"\2/\1"),
    (re.compile(r"(?<![\d-])(\d{1,2})-(\d{4})\b"), r"\1/\2"),
    (re.compile(r"\b(?:th|t)\.?(\d{1,2})(?=[/ ]|$)"), r"tháng \1"),
    (re.compile(r"(?<![\d/])(1[0-2]|0?[1-9])/([2-3]\d)(?![\d/])"), r"\1/20\2"),  # 3/25 = 3/2025: a month is never > 12
    # a bare m/yyyy is a month: '03/2026' -> 'tháng 03/2026' (not after tháng/quý, not inside d/m/yyyy)
    (re.compile(r"(?<![\d/])(?<!tháng )(?<!thang )(?<!quý )(?<!quy )(1[0-2]|0?[1-9])/(20\d{2})\b"), r"tháng \1/\2"),
]


def normalize_dates(q: str) -> str:
    for rx, rep in _DATES:
        q = rx.sub(rep, q)
    return q


def normalize_question(q: str, keep: set[str] | None = None) -> str:
    """Lowercase NFC text with raw telex decoded and abbreviations expanded; words in `keep` (shop names) untouched."""
    q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", q).lower()).strip()
    keep = keep or set()

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if w in keep:
            return w
        return telex_decode(w) or w

    q = _TOKEN.sub(fix, q)
    for rx, rep in _ABBR:
        q = rx.sub(rep, q)
    return normalize_dates(q)  # after telex: 'quys 3/2025' must read 'quý 3/2025' before the bare-month rule


_TONES = set(_TONE.values())
_FOLD = str.maketrans("ăâêôơưđ", "aaeoou" + "d")
_ASCII_CLUSTERS = {c.translate(_FOLD) for c in _CLUSTERS}
# non-Vietnamese words that recur in shop questions (units, sizes, channels); anything else unexplained is flagged
_KNOWN = {"ml", "l", "kg", "g", "mg", "mcg", "m", "cm", "mm", "x", "s", "xl", "size", "top", "hot", "check", "total",
          "bill", "cod", "oa", "zalo", "gas", "ok", "shop", "online", "app", "vat", "ship", "voucher", "sale", "combo",
          "topping", "order", "best", "seller", "revenue", "pin", "aa", "plus", "max", "kids"}


def is_syllable(w: str) -> bool:
    s = "".join(c for c in unicodedata.normalize("NFD", w) if c not in _TONES)
    s = unicodedata.normalize("NFC", s)
    on, nucleus, fin = _split(s)
    return bool(nucleus) and on + nucleus + fin == s and (nucleus in _CLUSTERS or nucleus in _ASCII_CLUSTERS)


def unknown_words(q: str, keep: set[str] | None = None) -> list[str]:
    """Words of the normalized question that are neither Vietnamese syllables, shop words nor known shop jargon."""
    keep = keep or set()
    out = []
    norm = normalize_question(q, keep)
    for m in _TOKEN.finditer(norm):
        w = m.group(0)
        glued = norm[m.start() - 1:m.start()].isdigit() or norm[m.end():m.end() + 1].isdigit()  # 105.000đ, NV002
        if not glued and w not in keep and w not in _KNOWN and not is_syllable(w) and w not in out:
            out.append(w)
    return out
