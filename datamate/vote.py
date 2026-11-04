"""Vote over candidates by executed result; confidence features; final decision."""
from dataclasses import dataclass, field

from datamate.scorer import score_one

TYPES = ("number", "percent", "string", "date", "boolean", "list", "table", "unanswerable")


@dataclass
class Cluster:
    answer: dict
    members: list[int] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.members)


def _same(a: dict, b: dict) -> bool:
    return score_one(a, {**b, "alias": []}) == 1


def cluster(results: list[dict | None]) -> list[Cluster]:
    """Group formatted answers that the scorer would treat as equal; largest first, ties to the earliest candidate."""
    out: list[Cluster] = []
    for i, r in enumerate(results):
        if r is None:
            continue
        hit = next((c for c in out if _same(r, c.answer)), None)
        if hit:
            hit.members.append(i)
        else:
            out.append(Cluster(r, [i]))
    return sorted(out, key=lambda c: (-c.size, c.members[0]))


def features(clusters: list[Cluster], n_total: int, n_repairs: list[int], hit_score: float, flags: list[str]) -> dict[str, float]:
    top = clusters[0] if clusters else None
    f = {
        "agree": top.size / n_total if top else 0.0,
        "valid": sum(c.size for c in clusters) / n_total,
        "n_clusters": float(len(clusters)),
        "mean_repairs": sum(n_repairs) / len(n_repairs) if n_repairs else 0.0,
        "hit": hit_score / 100,
        "flag_any": float(bool(flags)),
        "flag_period": float("period_outside_data" in flags),
        "flag_subjective": float("subjective" in flags),
        "flag_missing": float(any(f.startswith("missing:") for f in flags)),
    }
    for t in TYPES:
        f[f"type_{t}"] = float(bool(top) and top.answer["type"] == t)
    return f


def decide(clusters: list[Cluster], flags: list[str], p: float | None = None, tau: float = 0.0,
           agree: float = 1.0, agree_min: float = 0.0) -> dict:
    """unanswerable needs both a rule flag and the candidates agreeing (or none valid); one signal alone abstains."""
    if "period_outside_data" in flags:  # rulebook §7 verbatim; 15/15 precise on train
        return {"type": "unanswerable", "reason": "kỳ hỏi nằm ngoài khoảng ngày có dữ liệu"}
    top = clusters[0] if clusters else None
    if top is None:
        return {"type": "unanswerable", "reason": ", ".join(flags)} if flags else {"type": "abstain"}
    if top.answer["type"] == "unanswerable":
        return top.answer if flags else {"type": "abstain"}
    if p is not None and p <= tau:
        return {"type": "abstain"}
    if agree < agree_min:  # candidates split: a wrong answer costs more than an abstain
        return {"type": "abstain"}
    return top.answer
