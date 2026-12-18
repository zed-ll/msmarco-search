"""多阶段评测合并的协议一致性测试。"""

from __future__ import annotations

import pytest

from search_project.combine_metrics import combine


def _metrics(value: float, qids: int = 54, threshold: int = 2) -> dict:
    return {
        "MRR@10": value,
        "evaluated_qids": qids,
        "binary_relevance_threshold": threshold,
    }


def test_combine_keeps_each_stage_and_shared_protocol() -> None:
    combined = combine({"bm25": _metrics(0.65), "rrf": _metrics(0.76)})
    assert combined["stages"]["bm25"]["MRR@10"] == 0.65
    assert combined["stages"]["rrf"]["MRR@10"] == 0.76
    assert combined["evaluated_qids"] == 54
    assert combined["binary_relevance_threshold"] == 2


def test_combine_rejects_mismatched_qid_count() -> None:
    with pytest.raises(ValueError, match="qid"):
        combine({"bm25": _metrics(0.65, qids=54), "rrf": _metrics(0.76, qids=53)})


def test_combine_rejects_mismatched_threshold() -> None:
    with pytest.raises(ValueError, match="阈值"):
        combine({"bm25": _metrics(0.65, threshold=1), "rrf": _metrics(0.76, threshold=2)})
