from datamate.fewshot import select_fewshots
from datamate.vote import cluster, decide, features


def test_cluster_merges_equal_answers():
    rs = [{"type": "percent", "answer": 12.4}, {"type": "percent", "answer": 12.40}, None,
          {"type": "percent", "answer": 3.0}]
    cs = cluster(rs)
    assert [c.size for c in cs] == [2, 1]
    assert cs[0].answer == {"type": "percent", "answer": 12.4} and cs[0].members == [0, 1]


def test_cluster_strings_case_insensitive_and_unanswerable():
    cs = cluster([{"type": "string", "answer": "Latte (M)"}, {"type": "string", "answer": "latte (m)"},
                  {"type": "unanswerable", "reason": "a"}, {"type": "unanswerable", "reason": "b"}])
    assert [c.size for c in cs] == [2, 2]
    assert cs[0].answer["type"] == "string"  # tie: the cluster holding the earliest (greedy) candidate wins


def test_features():
    cs = cluster([{"type": "number", "answer": 1}, {"type": "number", "answer": 1}, {"type": "number", "answer": 2}, None])
    f = features(cs, n_total=4, n_repairs=[0, 1, 0, 2], hit_score=90, flags=["missing:stock"])
    assert f["agree"] == 0.5 and f["valid"] == 0.75 and f["n_clusters"] == 2
    assert f["mean_repairs"] == 0.75 and f["hit"] == 0.9 and f["flag_missing"] == 1 and f["flag_any"] == 1
    assert f["type_number"] == 1


def test_decide_without_calibrator():
    num = cluster([{"type": "number", "answer": 1}])
    un = cluster([{"type": "unanswerable", "reason": "x"}])
    assert decide(num, flags=[]) == {"type": "number", "answer": 1}
    assert decide([], flags=["period_outside_data"])["type"] == "unanswerable"
    assert decide([], flags=[]) == {"type": "abstain"}
    assert decide(un, flags=["subjective"])["type"] == "unanswerable"
    assert decide(un, flags=[]) == {"type": "abstain"}  # one signal only -> abstain
    assert decide(num, flags=[], p=0.4, tau=0.55) == {"type": "abstain"}


def test_select_fewshots_excludes_same_business():
    bank = [{"business_id": "a", "question_norm": "doanh thu tháng này", "code": "A"},
            {"business_id": "b", "question_norm": "doanh thu tháng này bao nhiêu", "code": "B"},
            {"business_id": "c", "question_norm": "tồn kho bia tiger", "code": "C"}]
    got = select_fewshots("doanh thu tháng này", bank, k=2, exclude_business="a")
    assert [g["code"] for g in got] == ["B", "C"]
    assert select_fewshots("x", [], k=3) == []


def test_period_outside_data_overrides_candidates():
    num = cluster([{"type": "number", "answer": 0}])
    assert decide(num, flags=["period_outside_data"])["type"] == "unanswerable"
    assert decide(num, flags=["missing:stock"]) == {"type": "number", "answer": 0}  # weaker flags do not override


def test_split_vote_abstains_under_agreement_floor():
    from datamate.vote import Cluster, decide
    top = Cluster({"type": "number", "answer": 5}, [0])
    assert decide([top], [], agree=1 / 3, agree_min=0.6) == {"type": "abstain"}
    assert decide([top], [], agree=2 / 3, agree_min=0.6) == {"type": "number", "answer": 5}


def test_implausible_answers_from_the_question_alone():
    from datamate.vote import implausible
    assert implausible({"type": "number", "answer": 0}, "doanh thu tháng 3/2025") == "zero or empty"
    assert implausible({"type": "percent", "answer": 130.0}, "nhóm cà phê chiếm bao nhiêu % doanh thu") == "percent out of range"
    assert implausible({"type": "number", "answer": 2.5}, "có bao nhiêu đơn hôm qua") == "count not a whole number"
    assert implausible({"type": "list", "answer": ["a", "b"]}, "top 3 mặt hàng bán chạy") == "top-k of another length"
    assert implausible({"type": "number", "answer": -5}, "doanh thu tháng này so với tháng trước chênh bao nhiêu") is None
    assert implausible({"type": "number", "answer": 1500000}, "doanh thu hôm qua") is None
