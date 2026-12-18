"""评测公式的单元测试。

构造的小字典仅用于验证 Recall/MRR/nDCG 数学与阈值行为，绝不用作项目实验数据。
"""

from __future__ import annotations

import math

from search_project.evaluate import dcg, evaluate_run


def test_dcg_matches_trec_eval_linear_gain() -> None:
    # trec_eval ndcg_cut 直接使用 qrels 相关性作为 gain，不再做 2^rel-1 变换。
    assert math.isclose(dcg([2, 1]), 2.0 + 1.0 / math.log2(3), rel_tol=1e-12)


def test_metrics_use_qrels_queries_and_positive_label_one() -> None:
    qrels = {
        "q1": {"p1": 1},
        "q2": {"p2": 2, "p3": 1},
    }
    run = {
        "q1": [("wrong", 9.0), ("p1", 8.0)],
        "q2": [("p3", 9.0), ("p2", 8.0)],
    }
    metrics = evaluate_run(qrels, run, cutoffs=[2], binary_threshold=1)
    assert math.isclose(metrics["Recall@2"], 1.0)
    # q1 首个正例在 rank 2，q2 首个正例在 rank 1。
    assert math.isclose(metrics["MRR@2"], 0.75)
    assert 0.0 < metrics["nDCG@2"] < 1.0
    assert metrics["evaluated_qids"] == 2


def test_unretrieved_query_gets_zero_not_dropped() -> None:
    qrels = {"q1": {"p1": 1}, "q2": {"p2": 1}}
    run = {"q1": [("p1", 1.0)]}
    metrics = evaluate_run(qrels, run, cutoffs=[10], binary_threshold=1)
    assert math.isclose(metrics["Recall@10"], 0.5)
    assert math.isclose(metrics["MRR@10"], 0.5)
