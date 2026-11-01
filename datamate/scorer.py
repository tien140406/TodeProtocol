"""Internal scorer mirroring the official metric (rulebook §9): +1 correct, -1 wrong, 0 abstain/missing."""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

EPS = 1e-6


def normalize_string(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = "".join(c if c.isalnum() or c.isspace() else " " for c in s)
    return re.sub(r"\s+", " ", s).strip()


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _cell_eq(p, g, alias=()) -> bool:
    if _is_num(g):
        return _is_num(p) and abs(p - g) < EPS
    if isinstance(g, bool) or g is None:
        return p is g
    if not isinstance(p, str):
        return False
    np_ = normalize_string(p)
    return any(np_ == normalize_string(c) for c in (g, *alias))


def _list_eq(p, g, alias) -> bool:
    if not isinstance(p, list) or len(p) != len(g):
        return False
    alias = alias or [[]] * len(g)
    return all(_cell_eq(pi, gi, ai or ()) for pi, gi, ai in zip(p, g, alias))


def _table_eq(p, g, alias) -> bool:
    if not isinstance(p, dict) or not isinstance(p.get("columns"), list) or not isinstance(p.get("rows"), list):
        return False
    gcols, pcols = g["columns"], p["columns"]
    if len(pcols) != len(gcols) or len(p["rows"]) != len(g["rows"]):
        return False
    gnorm = [normalize_string(c) for c in gcols]
    pnorm = [normalize_string(c) for c in pcols]
    # columns match by normalized name; otherwise by position
    order = [pnorm.index(c) for c in gnorm] if sorted(gnorm) == sorted(pnorm) else list(range(len(gcols)))
    alias = alias or [[]] * len(g["rows"])
    unmatched = list(range(len(g["rows"])))
    for prow in p["rows"]:
        if not isinstance(prow, list) or len(prow) != len(gcols):
            return False
        prow = [prow[i] for i in order]
        hit = next((j for j in unmatched
                    if _cell_eq(prow[0], g["rows"][j][0], alias[j] or ())
                    and all(_cell_eq(a, b) for a, b in zip(prow[1:], g["rows"][j][1:]))), None)
        if hit is None:
            return False
        unmatched.remove(hit)
    return True


def score_one(pred: dict | None, gold: dict) -> int:
    if not isinstance(pred, dict) or pred.get("type") in (None, "abstain"):
        return 0
    if "reason" in pred and not isinstance(pred["reason"], str):
        return 0  # unreadable line counts as blank (rulebook §7)
    gtype, ptype = gold["type"], pred["type"]
    if gtype == "unanswerable" or gold.get("answer") is None:
        return 1 if ptype == "unanswerable" else -1
    if ptype != gtype or "answer" not in pred:
        return -1
    p, g, alias = pred["answer"], gold["answer"], gold.get("alias") or []
    if gtype in ("number", "percent"):
        ok = _is_num(p) and abs(p - g) < EPS
    elif gtype == "boolean":
        ok = isinstance(p, bool) and p == g
    elif gtype == "date":
        ok = isinstance(p, str) and p.strip() == g
    elif gtype == "string":
        ok = _cell_eq(p, g, alias)
    elif gtype == "list":
        ok = _list_eq(p, g, alias)
    elif gtype == "table":
        ok = _table_eq(p, g, alias)
    else:
        ok = False
    return 1 if ok else -1


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_file(sub_path, answers_path, questions_path=None) -> dict:
    preds = {}
    for row in _read_jsonl(sub_path):
        preds.setdefault(row.get("id"), row)  # first line per id wins
    biz = {q["id"]: q["business_id"] for q in _read_jsonl(questions_path)} if questions_path else {}
    by_type = defaultdict(Counter)
    by_business = defaultdict(Counter)
    total = 0
    golds = _read_jsonl(answers_path)
    for gold in golds:
        s = score_one(preds.get(gold["id"]), gold)
        total += s
        key = {1: "correct", -1: "wrong", 0: "abstain"}[s]
        for bucket, k in ((by_type, gold["type"]), (by_business, biz.get(gold["id"]))):
            if k is not None:
                bucket[k]["n"] += 1
                bucket[k][key] += 1
    fmt = lambda d: {k: {f: v[f] for f in ("n", "correct", "wrong", "abstain")} for k, v in d.items()}
    return {"pa": total / len(golds) if golds else 0.0, "n": len(golds),
            "by_type": fmt(by_type), "by_business": fmt(by_business)}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: python -m datamate.scorer SUB ANSWERS [QUESTIONS]")
    print(json.dumps(score_file(*sys.argv[1:4]), ensure_ascii=False, indent=1))
