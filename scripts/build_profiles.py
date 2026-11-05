"""Build and validate the sales profile of every shop in a split (cached in .cache/profiles/).

usage: uv run python scripts/build_profiles.py data/train [biz_109 biz_110 ...]   (no shop names = every shop)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datamate.llm import LLM
from datamate.loader import load_cached
from datamate.profile import build_profile

OUT = Path(".cache/profiles")


def main(split: Path, only: list[str], base_url: str = "http://127.0.0.1:8080/v1") -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    llm = LLM(base_url, "qwen")
    shops = [d for d in sorted((split / "data").iterdir()) if not only or d.name in only]

    def one(d: Path):
        b = load_cached(d, Path(".cache/businesses"))
        prof, probs = build_profile(b, llm)
        (OUT / f"{d.name}.json").write_text(json.dumps({"profile": prof, "problems": probs}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
        return d.name, probs

    with ThreadPoolExecutor(4) as ex:
        for name, probs in ex.map(one, shops):
            print(f"{name}: {'OK' if not probs else 'PROBLEMS ' + ' | '.join(probs)}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
