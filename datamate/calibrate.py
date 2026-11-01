"""Abstain calibration: logistic regression + isotonic, leave-one-business-out; tau chosen to maximize PA."""
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class Calibrator:
    keys: list[str]
    lr: LogisticRegression
    iso: IsotonicRegression
    tau: float = 0.5

    def predict(self, feats: dict[str, float]) -> float:
        x = np.array([[feats.get(k, 0.0) for k in self.keys]])
        return float(self.iso.predict(self.lr.predict_proba(x)[:, 1])[0])

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "Calibrator":
        return pickle.loads(Path(path).read_bytes())


def _fit(keys: list[str], X: np.ndarray, y: np.ndarray) -> Calibrator:
    lr = LogisticRegression(max_iter=1000).fit(X, y)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(lr.predict_proba(X)[:, 1], y)
    return Calibrator(keys, lr, iso)


def fit_lobo(feats: list[dict], scores: list[int], groups: list[str]) -> tuple[Calibrator, list[float]]:
    """scores: +1 if the top answer was right, -1 if wrong. Returns the full-data model and out-of-fold p."""
    keys = sorted({k for f in feats for k in f})
    X = np.array([[f.get(k, 0.0) for k in keys] for f in feats])
    y = (np.array(scores) > 0).astype(int)
    g = np.array(groups)
    oof = np.zeros(len(y))
    for grp in sorted(set(groups)):
        test = g == grp
        if len(set(y[~test])) < 2:  # a fold with one class cannot be fitted; fall back to the base rate
            oof[test] = y[~test].mean() if (~test).any() else 0.5
            continue
        m = _fit(keys, X[~test], y[~test])
        oof[test] = m.iso.predict(m.lr.predict_proba(X[test])[:, 1])
    return _fit(keys, X, y), oof.tolist()


def choose_tau(p: list[float], scores: list[int]) -> float:
    """Answer when p > tau. Ties go to the higher (safer) tau."""
    best_tau, best = 1.0, 0.0  # tau=1: abstain on everything, PA 0
    for tau in sorted(set(p) | {0.0}):
        pa = sum(s for s, pi in zip(scores, p) if pi > tau)
        if pa > best or (pa == best and tau > best_tau):
            best_tau, best = tau, pa
    return best_tau
