"""Load every shop of a split and report tables, types and parse failures.

usage: uv run python scripts/scan_split.py data/train [--min-fail 0.0]
"""
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from datamate.loader import load_business


def main(split: Path, min_fail: float = 0.0) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    errors = 0
    for d in sorted((split / "data").iterdir()):
        t0 = time.time()
        try:
            b = load_business(d)
        except Exception:
            errors += 1
            print(f"!! {d.name} FAILED\n{traceback.format_exc()}")
            continue
        print(f"== {d.name}  tables={len(b.tables)}  data={b.data_start}..{b.data_end}  {time.time() - t0:.1f}s")
        for t in b.tables.values():
            df = t.df
            dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
            rng = "; ".join(f"{c}: {df[c].min():%Y-%m-%d}..{df[c].max():%Y-%m-%d}" for c in dates if df[c].notna().any())
            print(f"   {t.name}: {len(df)} rows, {len(df.columns) - 1} cols  [{rng}]")
            for c, f in t.parse_fail.items():
                if f > min_fail:
                    bad = df[c].isna().sum()
                    print(f"      fail {c}: {f:.1%}")
    print(f"errors: {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), float(sys.argv[3]) if len(sys.argv) > 3 else 0.0))
