"""qrels、TREC run 与 collection 对齐的单元测试。"""

from __future__ import annotations

import pytest

from search_project.io import (
    fetch_passages_by_id,
    iter_grouped_trec_run,
    load_qrels,
    load_trec_run,
    write_trec_run,
)


def test_qrels_duplicate_pid_keeps_highest_grade(tmp_path) -> None:
    qrels_path = tmp_path / "qrels.tsv"
    qrels_path.write_text("q1 0 p1 1\nq1 0 p1 2\n", encoding="utf-8")
    assert load_qrels(qrels_path) == {"q1": {"p1": 2}}


def test_trec_loader_honors_rank_and_deduplicates_pid(tmp_path) -> None:
    run_path = tmp_path / "run.trec"
    run_path.write_text(
        "q1 Q0 p2 2 100.0 system\n"
        "q1 Q0 p1 1 0.2 system\n"
        "q1 Q0 p1 3 999.0 duplicate\n",
        encoding="utf-8",
    )
    assert load_trec_run(run_path)["q1"] == [("p1", 0.2), ("p2", 100.0)]


def test_collection_lookup_fails_loudly_for_missing_pid(tmp_path) -> None:
    collection = tmp_path / "collection.tsv"
    collection.write_text("p1\tpassage one\n", encoding="utf-8")
    with pytest.raises(KeyError, match="缺少"):
        fetch_passages_by_id(collection, {"p1", "p2"})


def test_write_trec_run_removes_duplicate_pid(tmp_path) -> None:
    output = tmp_path / "generated.trec"
    write_trec_run([("q1", [("p1", 2.0), ("p1", 1.0), ("p2", 0.5)])], output, tag="unit")
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].split()[2:4] == ["p1", "1"]


def test_grouped_trec_run_is_rank_sorted_and_returns_line_boundary_offset(tmp_path) -> None:
    run_path = tmp_path / "run.trec"
    run_path.write_text(
        "q1 Q0 p2 2 0.2 system\n"
        "q1 Q0 p1 1 0.1 system\n"
        "q2 Q0 p3 1 0.3 system\n",
        encoding="utf-8",
    )
    groups = list(iter_grouped_trec_run(run_path))
    assert [(qid, rows) for qid, rows, _offset in groups] == [
        ("q1", [("p1", 0.1), ("p2", 0.2)]),
        ("q2", [("p3", 0.3)]),
    ]
    # 该 offset 可以安全用作下一次二进制读取的起点。
    assert run_path.read_bytes()[groups[0][2] - 1 : groups[0][2]] == b"\n"
    assert list(iter_grouped_trec_run(run_path, start_offset=groups[0][2]))[0][0] == "q2"


def test_grouped_trec_run_rejects_non_contiguous_qid(tmp_path) -> None:
    run_path = tmp_path / "bad.trec"
    run_path.write_text(
        "q1 Q0 p1 1 1.0 system\n"
        "q2 Q0 p2 1 1.0 system\n"
        "q1 Q0 p3 1 1.0 system\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="再次出现"):
        list(iter_grouped_trec_run(run_path))
