"""Expected answer type from the question wording (deterministic; measured on train answers)."""
import re

from datamate.linking import normalize_question, telex_fold

_K = r"\b([2-9]|1[0-9]?)"  # a small count like 'top 5', never a year like '2026'
_ENT = r"(mat hang|san pham|sp|mon|khach|khach hang|thuoc|nha cung cap|nhan vien|hang|tho|xe)"
_NAO = r"nao[fsrxj]?"  # 'naof' = raw telex for 'nào'

_TABLE = re.compile(rf"(\bkem\b|tung nguoi|moi nguoi|tung khach|moi khach).*(bao nhieu|so tien|so no|con no)")
_TABLE_K = re.compile(rf"top \d|{_K} {_ENT}\b")
_DATE = re.compile(rf"\b(thang|ngay|nam|quy) {_NAO}\b|\bkhi {_NAO}\b|\bngay bao nhieu\b")
_BOOL = re.compile(r"\b(co|phai) .*\b(khong|hong|ko|k)\b( (ha|a|vay|nhi|ta))?\s*\??$|\bco phai\b|\bco luon\b|\bdung khong\b|\bhay khong\b")
_PCT = re.compile(r"(^|\s)%|phan tram|\bti le\b|\bty le\b|\bti trong\b|\bty trong\b|tang truong")
_LIST = re.compile(rf"\btop \d|{_K} {_ENT}\b|liet ke|nhung {_ENT}\b|nhung gi\b|lan luot|moi loai|moi ben|moi thang|tu thang cu"
                   r"|\bchan\b.*\ble\b|\bnguyen\b.*\ble\b|\bmay \w+ .*\bmay \w+ le\b")
_STRING = re.compile(rf"\b{_ENT}\b.*\b{_NAO}\b|\bla gi\b|\bla chi\b|\bla ai\b|^ai\b|\bai (mua|ban|la|co|chi|lam|no)\b|\bai\b.*nhat")
_COUNT = re.compile(r"bao nhieu|\bmay\b|\bdem\b|\bso (mat hang|san pham|khach|don|lan|phieu|xe)\b")


def guess_type(question: str) -> str:
    s = telex_fold(normalize_question(question))
    if _TABLE.search(s) and _TABLE_K.search(s):
        return "table"
    if _DATE.search(s):
        return "date"
    if _BOOL.search(s) and not _COUNT.search(s):
        return "boolean"
    if _PCT.search(s):
        return "percent"
    if _LIST.search(s):
        return "list"
    if _STRING.search(s) and not _COUNT.search(s):
        return "string"
    return "number"


_MONTH_Q = re.compile(r"\bthang (nao[fsrxj]?|may)\b")


def asks_month(question: str) -> bool:
    """'tháng nào ...' asks for a month: rulebook §9 wants YYYY-MM (matches all 145 train date answers)."""
    return bool(_MONTH_Q.search(telex_fold(normalize_question(question))))
