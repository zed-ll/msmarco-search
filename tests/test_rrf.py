"""RRF 融合的确定性与排序测试。"""

from __future__ import annotations

import math

from search_project.rrf import fuse


def test_rrf_combines_rank_not_raw_score_scale() -> None:
    # 第二个 run 的分数尺度很大，不应压过 RRF 的排名规则。
    first = {"q": [("a", 0.1), ("b", 0.09)]}
    second = {"q": [("b", 999.0), ("a", 998.0)]}
    result = fuse([first, second], k=60)["q"]
    # a 与 b 的 RRF 分数相等，pid 是稳定 tie-break。
    assert [pid for pid, _score in result] == ["a", "b"]
    expected = 1 / 61 + 1 / 62
    assert math.isclose(result[0][1], expected, rel_tol=1e-12)


def test_rrf_rejects_no_documents_by_returning_empty_mapping() -> None:
    assert fuse([], k=60) == {}
