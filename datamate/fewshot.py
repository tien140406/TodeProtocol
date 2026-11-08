"""Few-shot bank (verified train solutions) and nearest-question retrieval."""
import json
from pathlib import Path

from rapidfuzz import fuzz, process

from datamate.linking import normalize_question


def load_bank(path: Path | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_fewshots(question: str, bank: list[dict], k: int = 3, exclude_business: str | None = None,
                    library: bool = False) -> list[dict]:
    """k nearest bank entries; exclude_business stops a train question from seeing its own shop's solutions.
    library=True (the shop has a validated `sales`): only examples that call the rulebook library, not raw-table code."""
    pool = [e for e in bank if e["business_id"] != exclude_business]
    if library and sum("sales." in e["code"] for e in pool) >= k:
        pool = [e for e in pool if "sales." in e["code"]]
    if not pool:
        return []
    hits = process.extract(normalize_question(question), [e["question_norm"] for e in pool],
                           scorer=fuzz.token_set_ratio, limit=k)
    return [{"question": pool[i]["question_norm"], "code": pool[i]["code"]} for _, _, i in hits]
