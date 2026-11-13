"""Rulebook rows by question: the rows a question touches are shown next to it, and rows the library was not written
against (new, or changed, compared with the reference rulebook) send the question to the model instead of the library.

Only sections 1-6 (the rules) are read; 7-10 are about unanswerable questions, file notation, answers and vocabulary.
"""
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from datamate.linking import normalize_question, telex_fold

# the rulebook the deterministic library implements (train split); shipped next to the few-shot bank
REFERENCE = Path(os.environ.get("DATAMATE_RULEBOOK_REF", "/code/assets/fewshot/rulebook_train.md"))
MAX_ROWS = 4
_TONES = {"̀", "́", "̃", "̉", "̣"}
_ROW = re.compile(r"^\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$")
_SECTION = re.compile(r"^##\s+(\d+)\.")
# function words and placeholders that carry no meaning in a rule's term ('Đến hết ngày X', 'N ngày gần nhất')
_STOP = set("la cua trong mot cac theo x d n nao duoc co va hay cho khi nhung voi tu den o tai".split())


@lru_cache(maxsize=8)
def rows(rulebook: str) -> tuple[tuple[str, str], ...]:
    """(term, default) of every rule row in sections 1-6."""
    out, section = [], 0
    for line in rulebook.splitlines():
        m = _SECTION.match(line)
        if m:
            section = int(m.group(1))
            continue
        m = _ROW.match(line)
        if m and 1 <= section <= 6 and not set(m.group(1)) <= set("-: ") and m.group(1) not in ("Luật", "Từ"):
            out.append((m.group(1), m.group(2)))
    return tuple(out)


def _toneless(w: str) -> str:
    """The word without its tone mark, vowel quality kept: 'hủy' and 'huỷ' are one word, 'mấy' and 'máy' are not."""
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", w) if c not in _TONES))


def _toks(text: str) -> list[tuple[str, str]]:
    """(word without its tone mark, accent-free word) pairs, without function words."""
    pairs = [(_toneless(w), telex_fold(w)) for w in re.findall(r"\w+", re.sub(r"[*`]", "", text.lower()))]
    return [(w, f) for w, f in pairs if f not in _STOP]


@lru_cache(maxsize=8)
def _terms(rulebook: str) -> tuple:
    """Per row: the word sets a question can match it by. The whole term always; a comma-separated alternative
    ('Khách quen, xe tới nhiều lần') when it has 3+ words, or 2 with one that no other row's term uses."""
    all_rows = rows(rulebook)
    df = {}
    for t, _ in all_rows:
        for f in {f for _, f in _toks(t)}:
            df[f] = df.get(f, 0) + 1
    out = []
    for t, _ in all_rows:
        sets = [frozenset(_toks(t))]
        for alt in re.split(r"[,;]", t)[: 99 if "," in t or ";" in t else 0]:
            a = frozenset(_toks(alt))
            if len(a) >= 3 or (len(a) == 2 and any(df[f] == 1 for _, f in a)):
                sets.append(a)
        out.append(tuple(sets))
    return tuple(out)


def _found(words: frozenset, exact: set[str], plain: set[str]) -> int:
    """Words of a term in the question. A question word written with accents must match the accents too ('mấy đơn'
    is not 'dòng máy'); one typed without accents matches by letters."""
    return sum(1 for w, f in words if w in exact or f in plain)


def relevant(question: str, rulebook: str, limit: int = MAX_ROWS) -> list[tuple[str, str]]:
    """Rule rows whose term is in the question: every word of a term of up to 3 words (or of an alternative),
    80% of a longer one. Best match first."""
    q = _toks(normalize_question(question))
    exact, plain = {w for w, _ in q}, {f for w, f in q if w == f}
    hit = []
    for i, ((t, d), sets) in enumerate(zip(rows(rulebook), _terms(rulebook))):
        best = 0.0
        for k, words in enumerate(sets):
            n = _found(words, exact, plain)
            need = len(words) if (k or len(words) <= 3) else -(-4 * len(words) // 5)
            if len(words) >= 2 and n >= need:
                best = max(best, n + n / len(words))
        if best:
            hit.append((-best, i, t, d))
    return [(t, d) for *_, t, d in sorted(hit)[:limit]]


def _words(s: str) -> list[str]:
    return [telex_fold(w) for w in re.findall(r"\w+", re.sub(r"[*`]", "", s.lower()))]


def _extends(old: list[str], new: list[str]) -> bool:
    """True when `new` only adds words to `old` (old is a subsequence of new)."""
    it = iter(new)
    return all(w in it for w in old)


@lru_cache(maxsize=8)
def foreign(rulebook: str, reference: str | None = None) -> frozenset[str]:
    """Terms of rows that are new in this rulebook, or whose default drops or replaces words of the reference row.
    Empty when the reference rulebook is not available (the library then runs as before)."""
    if reference is None:
        if not REFERENCE.exists():
            return frozenset()
        reference = REFERENCE.read_text(encoding="utf-8")
    ref = {" ".join(_words(t)): _words(d) for t, d in rows(reference)}
    return frozenset(t for t, d in rows(rulebook)
                     if " ".join(_words(t)) not in ref or not _extends(ref[" ".join(_words(t))], _words(d)))


def library_may_answer(question: str, rulebook: str, reference: str | None = None) -> bool:
    """False when the question touches a rule the library was not written against."""
    bad = foreign(rulebook, reference)
    return not bad or not any(t in bad for t, _ in relevant(question, rulebook, limit=99))
