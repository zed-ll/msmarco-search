"""流式双塔数据集的恢复语义测试。

这些测试不下载模型、不需要 GPU；它们验证最关键的“不把所有 triples 放进内存”
以及 checkpoint cursor 能重建同一确定性 shuffle 顺序。
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from search_project.train_dual_encoder import StreamCursor, TripleIterableDataset


def _write_part(path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_streaming_directory_uses_completed_parts_and_recovers_cursor(tmp_path) -> None:
    triples = tmp_path / "triples"
    triples.mkdir()
    rows = [
        {"qid": f"q{i}", "query": f"query {i}", "positive": f"positive {i}", "negatives": [f"negative {i}"]}
        for i in range(5)
    ]
    _write_part(triples / "part-00000.jsonl", rows[:3])
    _write_part(triples / "part-00001.jsonl", rows[3:])
    # 中断时留下的临时文件绝不能被当成完成数据。
    _write_part(triples / "part-00002.jsonl.partial", [{"query": "bad", "positive": "bad", "negatives": ["bad"]}])
    (triples / "manifest.json").write_text(json.dumps({"records": 5}), encoding="utf-8")

    dataset = TripleIterableDataset(triples_dir=triples, shuffle_buffer_size=2, seed=17)
    dataset.set_epoch(1)
    full = list(dataset)
    assert len(full) == 5
    assert {item[0] for item in full} == {f"query {i}" for i in range(5)}

    # 从第二条样本的“下一 cursor”恢复，结果必须是原确定性序列的后缀。
    dataset.set_epoch(1, full[1][3])
    assert list(dataset) == full[2:]


def test_legacy_single_jsonl_still_streams(tmp_path) -> None:
    path = tmp_path / "legacy.jsonl"
    _write_part(path, [
        {"query": "q1", "positive": "p1", "negatives": ["n1"]},
        {"query": "q2", "positive": "p2", "negatives": ["n2"]},
    ])
    dataset = TripleIterableDataset(triples=path, shuffle_buffer_size=10, seed=1)
    assert len(dataset) == 2
    assert {(query, positive, negative) for query, positive, negative, _cursor in dataset} == {
        ("q1", "p1", "n1"),
        ("q2", "p2", "n2"),
    }


def test_cursor_mapping_round_trip() -> None:
    assert StreamCursor.from_mapping({"window_index": 2, "row_offset": 3}) == StreamCursor(2, 3)
