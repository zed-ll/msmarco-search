"""冻结并核验最终 TREC 测试前的实验合同。

目的不是制造“看起来可复现”的文本，而是将会影响 TREC 输出的配置、checkpoint、
FAISS 索引和检索参数全部哈希记录。之后 08 脚本会先核验这些输入未变化，才允许读
TREC qrels 并写最终成绩。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def sha256(path: Path) -> str:
    """对单个文件流式计算 SHA256，不把大 checkpoint/索引读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_versions() -> dict[str, str | None]:
    """记录实际安装版本；缺包时写 None 而不是伪造版本号。"""
    packages: dict[str, str | None] = {}
    for name in (
        "torch",
        "transformers",
        "accelerate",
        "numpy",
        "pandas",
        "pyyaml",
        "tqdm",
        "faiss-cpu",
        "pyserini",
        "pytest",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def git_snapshot() -> dict[str, object]:
    """记录最终评测对应的代码提交；仓库没有 commit 时如实写 None。"""
    project_root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "-C", str(project_root), "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return {"commit": None, "dirty": None}
    if commit.returncode != 0:
        return {"commit": None, "dirty": None}
    return {
        "commit": commit.stdout.strip() or None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _is_transient(path: Path) -> bool:
    """排除会随本地运行产生的缓存文件，避免它们污染源码哈希。"""
    return (
        any(part in {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"} for part in path.parts)
        or path.suffix in {".pyc", ".pyo"}
    )


def expand_inputs(inputs: list[str]) -> list[Path]:
    """展开文件或目录输入；目录内文件逐个记录，避免把整个目录当作不透明黑箱。"""
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw).resolve()
        if not path.exists():
            raise FileNotFoundError(f"冻结输入不存在：{path}")
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                item
                for item in sorted(path.rglob("*"))
                if item.is_file() and not _is_transient(item)
            )
        else:
            raise ValueError(f"冻结输入既不是普通文件也不是目录：{path}")
    unique = {str(path): path for path in files}
    if not unique:
        raise ValueError("没有可冻结的文件。")
    return [unique[key] for key in sorted(unique)]


def reject_test_label_input(paths: list[Path]) -> None:
    """阻止把 TREC qrels/run 当作模型选择输入放入 freeze manifest。"""
    forbidden = ("qrels.trec", "2020qrels", "trec2020", "trec_2020")
    bad = [str(path) for path in paths if any(marker in path.name.lower() for marker in forbidden)]
    if bad:
        raise ValueError(
            "冻结清单不能包含 TREC qrels 或 TREC run；这会模糊“测试前冻结”的边界："
            + "; ".join(bad[:3])
        )


def parse_parameters(items: list[str]) -> dict[str, str]:
    """解析 key=value，并拒绝重复键以防后来参数静默覆盖。"""
    parameters: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--parameter 应是 key=value，实际为：{item}")
        key, value = item.split("=", 1)
        if not key or not value:
            raise ValueError(f"--parameter 键和值都不可为空：{item}")
        if key in parameters:
            raise ValueError(f"重复冻结参数：{key}")
        parameters[key] = value
    return parameters


def create(args: argparse.Namespace) -> None:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(
            f"冻结清单已存在：{output}。拒绝覆盖已有清单；请使用新路径，"
            "或确认旧清单不再需要后再手动归档。"
        )
    paths = expand_inputs(args.input)
    reject_test_label_input(paths)
    parameters = parse_parameters(args.parameter)
    required = {"trec_hits", "rrf_k", "binary_threshold"}
    missing = sorted(required.difference(parameters))
    if missing:
        raise ValueError("缺少必须冻结的运行参数：" + ", ".join(missing))
    manifest = {
        "protocol": "msmarco-trec-dl-2020-pretest-freeze-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": parameters,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
            "git": git_snapshot(),
        },
        "files": [
            {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in paths
        ],
        "statement": (
            "此清单在读取 TREC 2020 qrels 进行最终评测前创建。"
            "TREC qrels/run 不得作为模型或参数选择依据。"
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.name}.partial")
    partial.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(output)
    print(f"已冻结 {len(paths)} 个文件：{output}")


def load_manifest(path: str | Path) -> dict:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"冻结清单不存在：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != "msmarco-trec-dl-2020-pretest-freeze-v1":
        raise ValueError("不是本项目可识别的冻结清单。")
    if not isinstance(manifest.get("files"), list) or not isinstance(manifest.get("parameters"), dict):
        raise ValueError("冻结清单缺少 files 或 parameters。")
    return manifest


def verify(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest)
    bad: list[str] = []
    for record in manifest["files"]:
        path = Path(record["path"])
        if not path.is_file():
            bad.append(f"缺失：{path}")
            continue
        if path.stat().st_size != record.get("size_bytes"):
            bad.append(f"大小变化：{path}")
            continue
        if sha256(path) != record.get("sha256"):
            bad.append(f"SHA256 变化：{path}")
    if bad:
        raise RuntimeError("冻结输入已变化，拒绝 TREC 评测：\n" + "\n".join(bad[:20]))
    print(f"冻结核验通过：{len(manifest['files'])} 个文件未变化。")


def get_parameter(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest)
    try:
        print(manifest["parameters"][args.key])
    except KeyError as exc:
        raise KeyError(f"冻结清单未包含参数：{args.key}") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    create_parser = commands.add_parser("create", help="在 TREC 测试前冻结配置、模型和索引。")
    create_parser.add_argument("--output", required=True)
    create_parser.add_argument("--input", nargs="+", required=True,
                               help="可重复传入文件或目录；目录会递归展开并逐文件哈希。")
    create_parser.add_argument("--parameter", action="append", default=[],
                               help="可重复传入 key=value。必须含 trec_hits/rrf_k/binary_threshold。")

    verify_parser = commands.add_parser("verify", help="核验所有冻结输入仍未变化。")
    verify_parser.add_argument("--manifest", required=True)

    get_parser = commands.add_parser("get", help="读取一个被冻结的运行参数，供脚本使用。")
    get_parser.add_argument("--manifest", required=True)
    get_parser.add_argument("--key", required=True)

    args = parser.parse_args()
    if args.command == "create":
        create(args)
    elif args.command == "verify":
        verify(args)
    else:
        get_parameter(args)


if __name__ == "__main__":
    main()
