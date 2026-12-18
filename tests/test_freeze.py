"""冻结清单的合同测试；使用临时文件，不涉及任何实验数据。"""

from __future__ import annotations

from argparse import Namespace

import pytest

from search_project.freeze import create, expand_inputs, load_manifest, verify


def test_freeze_create_and_verify(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    manifest = tmp_path / "frozen.json"
    create(
        Namespace(
            input=[str(config)],
            output=str(manifest),
            parameter=[
                "trec_hits=1000",
                "rrf_k=60",
                "binary_threshold=2",
            ],
        )
    )
    loaded = load_manifest(manifest)
    assert loaded["parameters"]["rrf_k"] == "60"
    assert "environment" in loaded
    assert "packages" in loaded["environment"]
    verify(Namespace(manifest=str(manifest)))


def test_freeze_refuses_to_overwrite_existing_manifest(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    manifest = tmp_path / "frozen.json"
    args = Namespace(
        input=[str(config)],
        output=str(manifest),
        parameter=["trec_hits=1000", "rrf_k=60", "binary_threshold=2"],
    )
    create(args)
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        create(args)


def test_freeze_detects_changed_input(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    manifest = tmp_path / "frozen.json"
    args = Namespace(
        input=[str(config)],
        output=str(manifest),
        parameter=["trec_hits=1000", "rrf_k=60", "binary_threshold=2"],
    )
    create(args)
    config.write_text("seed: 43\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="已变化"):
        verify(Namespace(manifest=str(manifest)))

def test_freeze_expands_directories_without_cache_files(tmp_path) -> None:
    source = tmp_path / "src"
    (source / "pkg").mkdir(parents=True)
    (source / "pkg" / "module.py").write_text("x = 1\n", encoding="utf-8")
    (source / "pkg" / "__pycache__").mkdir()
    (source / "pkg" / "__pycache__" / "module.cpython-312.pyc").write_bytes(b"cache")
    files = expand_inputs([str(source)])
    assert [path.name for path in files] == ["module.py"]
