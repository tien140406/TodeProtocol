import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from build_v17 import contradicted, voted  # noqa: E402

N = lambda v: {"type": "number", "answer": v}


def test_rewrite_dropped_only_when_code_agrees_on_something_else():
    assert contradicted(N(5), [N(7)] * 3 + [N(5)], 0.75)
    assert not contradicted(N(5), [N(5)] * 4, 0.75)
    assert not contradicted(N(5), [N(7), N(7), N(5), None], 0.75)  # split code vote: keep the rewrite answer


def test_abstained_answered_from_merged_votes_when_plausible():
    assert voted([N(9)] * 6 + [N(3), None], "doanh thu tháng 3", 0.75) == N(9)
    assert voted([N(9)] * 5 + [N(3)] * 3, "doanh thu tháng 3", 0.75) is None
    assert voted([N(0)] * 8, "doanh thu tháng 3", 0.75) is None  # zero is implausible
