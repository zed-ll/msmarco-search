"""流式 hard-negative / triples 输出的回归测试。"""

from __future__ import annotations

import json
import sys

from search_project import negative_mining


def _run_main(monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["negative_mining", *args])
    negative_mining.main()


def test_streaming_mining_writes_atomic_parts_and_can_resume(tmp_path, monkeypatch) -> None:
    queries = tmp_path / "queries.tsv"
    qrels = tmp_path / "qrels.tsv"
    collection = tmp_path / "collection.tsv"
    run = tmp_path / "bm25.trec"
    output_dir = tmp_path / "triples"
    queries.write_text("q1\tfirst query\nq2\tsecond query\n", encoding="utf-8")
    qrels.write_text("q1 0 p1 1\nq2 0 p3 1\n", encoding="utf-8")
    collection.write_text("p1\tpositive one\np2\tnegative one\np3\tpositive two\n", encoding="utf-8")
    run.write_text(
        "q1 Q0 p1 1 2.0 system\n"
        "q1 Q0 p2 2 1.0 system\n"
        "q2 Q0 p3 1 2.0 system\n"
        "q2 Q0 p1 2 1.0 system\n",
        encoding="utf-8",
    )
    common_args = (
        "--queries", str(queries),
        "--qrels", str(qrels),
        "--collection", str(collection),
        "--run", str(run),
        "--output-dir", str(output_dir),
        "--records-per-shard", "1",
    )
    _run_main(monkeypatch, *common_args)

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["records"] == 2
    assert [part["file"] for part in manifest["parts"]] == ["part-00000.jsonl", "part-00001.jsonl"]
    first = json.loads((output_dir / "part-00000.jsonl").read_text(encoding="utf-8"))
    assert first["qid"] == "q1"
    assert first["positive"] == "positive one"
    assert first["negatives"] == ["negative one"]
    assert not list(output_dir.glob("*.partial"))

    # 已完成目录重新执行时必须显式 --resume；无效 partial 不会被当作完成分片。
    (output_dir / "part-99999.jsonl.partial").write_text("half", encoding="utf-8")
    _run_main(monkeypatch, *common_args, "--resume")
    assert json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))["records"] == 2
    assert (output_dir / "part-99999.jsonl.partial").is_file()
