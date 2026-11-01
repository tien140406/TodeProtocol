import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_train", Path(__file__).parent.parent / "scripts" / "eval_train.py")
eval_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_train)

QS = [{"id": f"q{b}_{i}", "business_id": f"biz_{b:02d}"} for b in range(30) for i in range(10)]


def test_sample_smaller_than_shop_count():
    assert len(eval_train.stratified(QS, 2, 0)) == 2


def test_sample_spreads_over_shops_and_is_deterministic():
    s = eval_train.stratified(QS, 300, 0)
    assert len(s) == 300 and len({q["business_id"] for q in s}) == 30
    assert eval_train.stratified(QS, 45, 0) == eval_train.stratified(QS, 45, 0)
    assert len(eval_train.stratified(QS, 45, 0)) == 45
