import random

from datamate.calibrate import choose_tau, fit_lobo


def synthetic(n=600, seed=0):
    rng = random.Random(seed)
    feats, scores, groups = [], [], []
    for i in range(n):
        agree = rng.random()
        correct = rng.random() < agree  # higher agreement -> more often right
        feats.append({"agree": agree, "valid": 1.0, "flag_any": 0.0})
        scores.append(1 if correct else -1)
        groups.append(f"biz_{i % 10}")
    return feats, scores, groups


def test_lobo_tau_beats_answer_all():
    feats, scores, groups = synthetic()
    cal, oof = fit_lobo(feats, scores, groups)
    tau = choose_tau(oof, scores)
    assert 0 < tau < 1
    pa_all = sum(scores) / len(scores)
    pa_tau = sum(s for s, p in zip(scores, oof) if p > tau) / len(scores)
    assert pa_tau >= pa_all and pa_tau > 0
    assert 0 <= cal.predict({"agree": 0.9, "valid": 1.0, "flag_any": 0.0}) <= 1
    assert cal.predict({"agree": 0.95, "valid": 1.0, "flag_any": 0.0}) >= cal.predict({"agree": 0.05, "valid": 1.0, "flag_any": 0.0})


def test_choose_tau_prefers_abstaining_when_everything_is_wrong():
    assert choose_tau([0.9, 0.8, 0.7], [-1, -1, -1]) >= 0.9
