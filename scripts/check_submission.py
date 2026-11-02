"""Validate submission.jsonl against questions.jsonl before uploading (format rules, rulebook §9).

usage: uv run python scripts/check_submission.py data/public_test result/public_v3/submission.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

TYPES = {"number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain"}


def check(split: Path, sub_path: Path) -> list[str]:
    qids = [json.loads(l)["id"] for l in open(split / "questions.jsonl", encoding="utf-8")]
    errors, seen = [], Counter()
    for n, line in enumerate(open(sub_path, encoding="utf-8"), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"line {n}: not JSON")
            continue
        seen[r.get("id")] += 1
        t, a = r.get("type"), r.get("answer")
        if t not in TYPES:
            errors.append(f"line {n}: bad type {t!r}")
        elif t in ("number", "percent") and (isinstance(a, bool) or not isinstance(a, (int, float))):
            errors.append(f"line {n}: {t} answer must be a JSON number, got {a!r}")
        elif t == "boolean" and not isinstance(a, bool):
            errors.append(f"line {n}: boolean answer {a!r}")
        elif t in ("string", "date") and not isinstance(a, str):
            errors.append(f"line {n}: {t} answer must be a string")
        elif t == "list" and not isinstance(a, list):
            errors.append(f"line {n}: list answer must be an array")
        elif t == "table" and not (isinstance(a, dict) and isinstance(a.get("columns"), list) and isinstance(a.get("rows"), list)):
            errors.append(f"line {n}: table needs columns and rows")
        elif t == "unanswerable" and "reason" in r and not isinstance(r["reason"], str):
            errors.append(f"line {n}: reason must be a string")
    missing = [q for q in qids if q not in seen]
    dup = [q for q, c in seen.items() if c > 1]
    extra = [q for q in seen if q not in set(qids)]
    if missing:
        errors.append(f"{len(missing)} question ids missing, e.g. {missing[:3]}")
    if dup:
        errors.append(f"{len(dup)} ids appear more than once, e.g. {dup[:3]}")
    if extra:
        errors.append(f"{len(extra)} ids not in questions.jsonl")
    return errors


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    split, sub = Path(sys.argv[1]), Path(sys.argv[2])
    errs = check(split, sub)
    types = Counter(json.loads(l).get("type") for l in open(sub, encoding="utf-8"))
    print("types:", dict(types))
    print("OK" if not errs else "\n".join(errs))
    sys.exit(1 if errs else 0)
