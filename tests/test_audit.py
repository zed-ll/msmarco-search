"""数据审计的轻量合同测试。"""

from __future__ import annotations

from search_project.audit import count_collection


def test_collection_count_reports_qrels_pid_alignment(tmp_path) -> None:
    collection = tmp_path / "collection.tsv"
    collection.write_text("p1\tfirst\np2\tsecond\np2\tduplicate\n", encoding="utf-8")
    report, matched = count_collection(collection, {"p1", "p3"})
    assert report["rows"] == 3
    assert report["unique_pids"] == 2
    assert report["duplicate_pids"] == 1
    assert matched == {"p1"}
