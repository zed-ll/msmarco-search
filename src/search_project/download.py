"""配置驱动的官方数据下载器。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, output: Path) -> None:
    """下载官方文件，并在成功前不生成正式文件。

    优先使用 ``aria2c`` 的多连接下载（MS MARCO 归档通常明显快于单连接 curl）；
    未安装时再回退到 curl。无论哪种工具，下载目标固定为 ``.partial``，成功
    返回后才原子改名为正式文件。这样中断不会让后续运行把半个压缩包当成可用数据。
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    if shutil.which("aria2c") is not None:
        # aria2 的控制文件与 partial 同目录；--continue 支持实例关机后的续传。
        command = [
            "aria2c", "--continue=true", "--max-connection-per-server=8",
            "--split=8", "--min-split-size=1M", "--file-allocation=none",
            "--dir", str(partial.parent), "--out", partial.name, url,
        ]
    elif shutil.which("curl") is not None:
        command = [
            "curl", "-L", "--fail", "--retry", "5", "--continue-at", "-",
            "-o", str(partial), url,
        ]
    else:
        raise RuntimeError("未找到 aria2c 或 curl。请安装任一下载工具后重新运行。")
    print("执行：", " ".join(command))
    subprocess.run(command, check=True)
    partial.replace(output)


def extract_tar_safely(archive_path: Path, destination: Path) -> None:
    """解压 tar.gz 前拒绝路径穿越成员，兼容 Python 3.10+。

    不直接使用 archive.extractall 的默认行为：恶意或错误归档内的 ../ 路径可能把
    文件写到 data/raw 之外。官方数据通常可信，但输入校验应当保持存在。
    """
    destination_resolved = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            target = (destination / member.name).resolve()
            try:
                target.relative_to(destination_resolved)
            except ValueError as exc:
                raise RuntimeError(f"拒绝路径穿越归档成员：{member.name}") from exc
            if member.issym() or member.islnk():
                raise RuntimeError(f"拒绝含链接的归档成员：{member.name}")
        archive.extractall(destination, members=members)


def extract_gzip_safely(archive_path: Path, output_path: Path) -> None:
    """解压单文件 .gz，并通过临时文件避免中断留下半截 query TSV。"""
    temporary = output_path.with_name(output_path.name + ".partial")
    with gzip.open(archive_path, "rb") as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    temporary.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    raw_dir = root / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    for name, item in cfg["downloads"].items():
        url = str(item.get("url", "")).strip()
        filename = str(item.get("filename", "")).strip()
        expected = str(item.get("sha256", "")).strip().lower()
        if not url or not filename:
            raise ValueError(f"downloads.{name} 缺少 url 或 filename。")
        target = raw_dir / filename
        if not target.exists() or target.stat().st_size == 0:
            download(url, target)
        else:
            print(f"复用已有文件：{target}")
        actual = sha256(target)
        if expected:
            if actual != expected:
                raise RuntimeError(f"{target} SHA256 不匹配：实际 {actual}，期望 {expected}。")
            print(f"SHA256 通过：{target.name}")
        else:
            print(f"警告：{target.name} 未配置官方 SHA256；本地计算值为 {actual}")
        if args.extract and target.suffixes[-2:] == [".tar", ".gz"]:
            print(f"解压：{target}")
            extract_tar_safely(target, raw_dir)
        elif args.extract and target.suffix == ".gz":
            extract_to = str(item.get("extract_to", target.with_suffix("").name)).strip()
            if not extract_to or Path(extract_to).name != extract_to:
                raise ValueError(f"downloads.{name}.extract_to 必须是 data/raw 下的文件名。")
            print(f"解压：{target} -> {extract_to}")
            extract_gzip_safely(target, raw_dir / extract_to)
    print("下载阶段完成。请运行数据审计，不要直接开始训练。")


if __name__ == "__main__":
    main()
