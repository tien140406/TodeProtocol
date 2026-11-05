"""How well datamate/audit.py tells a wrong profile from a right one, on train shops (profiles known to be right).

Silence: the right profile must pass. Then each profile is broken on purpose, one role at a time, and the audit
must flag it (detected) and, for the amount column, put the right column back (repaired).
usage: uv run python scripts/eval_audit.py data/train
"""
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

from datamate.audit import _numeric, audit, repair
from datamate.loader import load_cached
from datamate.profile import _readme_first, normalize_profile, validate_profile
from datamate.sales import Sales

AS_OF = date(2026, 12, 31)


def corruptions(p: dict, b):
    lp = p["lines"]
    for c in _numeric(b.tables[lp["table"]].df):
        if c not in (lp.get("qty"), lp.get("amount"), lp.get("base_qty")):
            yield "amount", c, {**p, "lines": {**lp, "amount": c}}
    d = p["date"]
    df = b.tables[d["table"]].df
    for c in df.columns:
        if c != d["column"] and pd.api.types.is_datetime64_any_dtype(df[c]):
            yield "date", c, {**p, "date": {**d, "column": c}}
    st = p.get("status")
    if st and st.get("cancelled") and st.get("completed"):  # cancelled and completed values swapped
        yield "status", "swap", {**p, "status": {**st, "cancelled": st["completed"], "completed": st["cancelled"]}}
    if p.get("units") or lp.get("base_qty"):
        yield "units", "dropped", {**p, "units": None, "lines": {**lp, "base_qty": None}}


def main(split: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tot = Counter()
    for d in sorted((split / "data").iterdir()):
        b = load_cached(d, Path(".cache/businesses"))
        p = _readme_first(b, AS_OF)
        if p is None:
            f = Path(".cache/profiles") / f"{d.name}.json"
            saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            p = normalize_profile(saved["profile"], b) if saved.get("profile") else None
            if p is None or validate_profile(p, b):
                print(d.name, "no profile")
                continue
        tables = {k: t.df for k, t in b.tables.items()}
        right = Sales(tables, p, AS_OF)
        probs = audit(right, b)
        tot["shops"] += 1
        tot["false_alarm"] += bool(probs)
        line = [f"{d.name}: right profile {'FLAGGED ' + str(probs) if probs else 'ok'}"]
        for role, col, bad in corruptions(p, b):
            try:
                s = Sales(tables, bad, AS_OF)
            except Exception:
                tot[f"{role}_crash"] += 1  # the library refuses it: the shop falls back anyway
                continue
            same = (s.df["day"].equals(right.df["day"]) if role == "date"
                    else s.df["base_qty"].sum() == right.df["base_qty"].sum() if role == "units"
                    else s.revenue(None, AS_OF) == right.revenue(None, AS_OF))
            if same:
                tot[f"{role}_harmless"] += 1  # same numbers as the right profile (a duplicate column): nothing to catch
                continue
            hit = any(x.startswith(role) for x in audit(s, b))
            tot[f"{role}_n"] += 1
            tot[f"{role}_detected"] += hit
            if role in ("amount", "units") and hit:
                fixed, _, _ = repair(bad, b, AS_OF)
                tot[f"{role}_repaired"] += (fixed is not None and fixed.df["base_qty"].sum() == right.df["base_qty"].sum()
                                            and fixed.revenue(None, AS_OF) == right.revenue(None, AS_OF))
            if not hit:
                line.append(f"  missed {role} -> {col}")
        print("\n".join(line))
    print(dict(tot))
    for role in ("amount", "date", "status", "units"):
        if tot[f"{role}_n"]:
            print(f"{role}: detected {tot[f'{role}_detected']}/{tot[f'{role}_n']}"
                  + (f", repaired {tot[role + '_repaired']}" if role in ("amount", "units") else ""))
    print(f"false alarms on right profiles: {tot['false_alarm']}/{tot['shops']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
