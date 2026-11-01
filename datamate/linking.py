"""Question normalization and value linking (accent-insensitive on both sides, returns original names)."""
import re
import unicodedata
from dataclasses import dataclass

import pandas as pd
from rapidfuzz import fuzz, process, utils

from datamate.cleaners import norm_key
from datamate.loader import Business

LINK_CUTOFF = 85
MAX_DISTINCT = 5000

_ABBR = [(re.compile(p), r) for p, r in [
    (r"\bdthu\b", "doanh thu"), (r"\bsl\b", "số lượng"), (r"\bsp\b", "sản phẩm"),
    (r"\b(bn|bnhiu|bnhieu|bao nhiu|bao nhiêu)\b", "bao nhiêu"), (r"\b(đc|dc|đươc)\b", "được"),
    (r"\btrc\b", "trước"), (r"\bvs\b", "với"), (r"\bz\b", "vậy"), (r"\bko\b", "không"),
    (r"\bnhìu\b", "nhiều"), (r"\bhnay\b", "hôm nay"), (r"\bhqua\b", "hôm qua"), (r"\bntn\b", "như thế nào"),
    # frequent telex typos seen in questions
    (r"\btoongr\b", "tổng"), (r"\bdduwowcj\b", "được"), (r"\blaij\b", "lại"), (r"\bheets\b", "hết"),
    (r"\bhoom\b", "hôm"), (r"\bvaayj\b", "vậy"), (r"\bgiumf\b", "giùm"), (r"\btieenf\b", "tiền"),
    (r"\bhangf\b", "hàng"), (r"\bthangs\b", "tháng"),
]]
_TELEX_MARK = re.compile(r"dd|aa|ee|oo|aw|ow|uw")
_TELEX_SUBS = [("dd", "d"), ("aa", "a"), ("ee", "e"), ("oo", "o"), ("aw", "a"), ("ow", "o"), ("uw", "u"), ("w", "")]


@dataclass
class EntityHit:
    table: str
    column: str
    value: str
    score: float


def normalize_question(q: str) -> str:
    q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", q).lower()).strip()
    for rx, rep in _ABBR:
        q = rx.sub(rep, q)
    return q


def _fold_token(t: str) -> str:
    if not t.isalpha() or not _TELEX_MARK.search(t):
        return t
    if t[-1] in "sfrxj":
        t = t[:-1]
    for a, b in _TELEX_SUBS:
        t = t.replace(a, b)
    return t


def telex_fold(q: str) -> str:
    """Accent-free lowercase text with raw telex typing ('toongr', 'dduwowcj') folded to plain letters."""
    return " ".join(_fold_token(t) for t in norm_key(q).split())


def _index(b: Business) -> list[tuple[str, str, str, str]]:
    """(table, column, value, folded value) for text columns with a manageable number of names."""
    cached = getattr(b, "_entity_index", None)
    if cached is not None:
        return cached
    rows = []
    for t in b.tables.values():
        for c in t.df.columns:
            if c == "_source" or not (pd.api.types.is_object_dtype(t.df[c]) or pd.api.types.is_string_dtype(t.df[c])):
                continue
            vals = t.df[c].dropna().astype(str).unique()
            if not 3 <= len(vals) <= MAX_DISTINCT:
                continue
            for v in vals:
                k = utils.default_process(norm_key(v))
                if len(k) < 4 or (" " not in k and len(k) < 6):
                    continue  # units, statuses, short codes: too generic to link
                rows.append((t.name, c, v, k))
    b._entity_index = rows
    return rows


def link_entities(q: str, b: Business, top_k: int = 5) -> list[EntityHit]:
    idx = _index(b)
    if not idx:
        return []
    choices = [r[3] for r in idx]
    best: dict[str, EntityHit] = {}
    for query in {utils.default_process(norm_key(q)), utils.default_process(telex_fold(q))}:
        for _, score, i in process.extract(query, choices, scorer=fuzz.token_set_ratio,
                                           processor=None, limit=top_k * 8, score_cutoff=LINK_CUTOFF):
            t, c, v, _ = idx[i]
            if v not in best or best[v].score < score:
                best[v] = EntityHit(t, c, v, score)
    return sorted(best.values(), key=lambda h: (-h.score, -len(h.value)))[:top_k]
