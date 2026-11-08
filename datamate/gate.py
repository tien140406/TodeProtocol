"""Which questions the code-writing LLM path may answer at all.

A wrong answer costs -1 and an abstain 0, so a question kind the LLM path gets right less than half the time is
better skipped. Kinds and rates come from train eval logs (scripts/eval_train.py, LLM-path answers only):
debt 6%, delivery 0%, shift 29%, unit quantities 50%, profit 50% (2026-11-04, ~300 answers). On the public test the
LLM path was ~20 points less precise than on train, so the cut is set well above 50%.
"""
import re

from datamate.direct import _text

KINDS = [
    ("debt", r"\bno\b|cong no|tra no|ghi no|mua chiu|con thieu|tuoi no"),
    ("delivery", r"\bgiao\b|dot hang|xe cho|chuyen hang"),
    ("profit", r"\blai\b|\bloi\b|loi nhuan|gia von"),
    ("expiry", r"han dung|het han|han su dung"),
    ("channel", r"\bkenh\b|zalo|facebook|shopee|tai quay|dien thoai|online|tiktok"),
    ("shift", r"\bca (sang|chieu|toi)\b"),
    ("unit_qty", r"\b(bao nhieu|may|so) (kg|ly|dia|cai|chai|lon|hop|goi|thung|bao|vien|tuyp|bo|cuon|cay|met|m3|xe|vi|chiec)\b"),
]
SKIP = {"debt", "delivery", "profit", "expiry", "channel", "shift", "unit_qty"}


def kind(question: str) -> str | None:
    s = _text(question)
    return next((k for k, rx in KINDS if re.search(rx, s)), None)


# a skipped kind is let through when the shop has the rulebook helper for it (shown to the model in the prompt): the model
# then calls exact code instead of recomputing the rule from raw tables, which is what it got wrong
_HELPER = {
    "debt": lambda s: s.debt is not None,
    "profit": lambda s: s._line_cost() is not None,
    "channel": lambda s: s.df["channel"].notna().any(),
    "shift": lambda s: s.df["hour"].notna().any(),
    "unit_qty": lambda s: bool(s.base_units()),
}


def llm_may_answer(question: str, sales=None) -> bool:
    k = kind(question)
    if k not in SKIP:
        return True
    try:
        return sales is not None and k in _HELPER and bool(_HELPER[k](sales))
    except Exception:
        return False
