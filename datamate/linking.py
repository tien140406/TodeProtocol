"""Question normalization and value linking (accent-insensitive on both sides, returns original names)."""
import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd
from rapidfuzz import fuzz, process, utils

from datamate.cleaners import norm_key
from datamate.loader import Business
from datamate.vnlang import normalize_question, telex_decode  # noqa: F401  (re-exported)

LINK_CUTOFF = 85
MAX_DISTINCT = 5000

_TELEX_MARK = re.compile(r"dd|aa|ee|oo|aw|ow|uw")
_TELEX_SUBS = [("dd", "d"), ("aa", "a"), ("ee", "e"), ("oo", "o"), ("aw", "a"), ("ow", "o"), ("uw", "u"), ("w", "")]


@dataclass
class EntityHit:
    table: str
    column: str
    value: str
    score: float
    also: list = field(default_factory=list)  # other 'table.column' holding the same name (alias columns)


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
            elif best[v].score == score and (best[v].table, best[v].column) != (t, c) and f"{t}.{c}" not in best[v].also:
                best[v].also.append(f"{t}.{c}")
    return sorted(best.values(), key=lambda h: (-h.score, -len(h.value)))[:top_k]


def shop_words(b: Business) -> set[str]:
    """Lowercase words of the shop's names (products, customers...): protected from telex decoding."""
    cached = getattr(b, "_shop_words", None)
    if cached is None:
        cached = b._shop_words = {w for _, _, v, _ in _index(b) for w in re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", v.lower()))}
    return cached
