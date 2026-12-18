"""MS MARCO 输入文件审计。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from .io import iter_collection, load_pairs, load_qrels, require_file


def file_fingerprint(path: Path, with_sha256: bool) -> dict:
    """记录文件大小；可选计算 SHA256，作为本次真实数据输入的不可变证据。"""
    result = {"path": str(path), "size_bytes": path.stat().st_size}
    if with_sha256:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        result["sha256"] = digest.hexdigest()
    return result


def count_collection(path: Path, qrel_pids: set[str]) -> tuple[dict, set[str]]:
    """流式检查 collection，并同时验证 qrels 中的 pid 是否真的存在。

    不能把完整 884 万 passage 文本放入内存；这里仅保存 pid 集合和 qrels 所需的
    pid 子集。这样一个完整扫描既能检查重复 ID，也能检查标注对齐。
    """
    seen = set()
    matched_qrel_pids: set[str] = set()
    count = 0
    duplicate = 0
    for pid, _text in iter_collection(path):
        count += 1
        if pid in seen:
            duplicate += 1
        else:
            seen.add(pid)
        if pid in qrel_pids:
            matched_qrel_pids.add(pid)
    return {"rows": count, "unique_pids": len(seen), "duplicate_pids": duplicate}, matched_qrel_pids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sha256", action="store_true",
                        help="为所有输入文件计算 SHA256；完整 collection 会额外耗费一次顺序读取。")
    args = parser.parse_args()
    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    files = {name: root / value for name, value in cfg["files"].items()}
    for key in ("collection", "queries_train", "queries_dev", "qrels_train", "qrels_dev"):
        require_file(files[key])

    train_queries = load_pairs(files["queries_train"])
    dev_queries = load_pairs(files["queries_dev"])
    train_qrels = load_qrels(files["qrels_train"])
    dev_qrels = load_qrels(files["qrels_dev"])
    qid_overlap = sorted(set(train_queries).intersection(dev_queries))
    train_missing = sorted(set(train_qrels).difference(train_queries))
    dev_missing = sorted(set(dev_qrels).difference(dev_queries))
    qrel_pids = {
        pid
        for qrel_set in (train_qrels, dev_qrels)
        for judged in qrel_set.values()
        for pid in judged
    }
    collection_report, matched_qrel_pids = count_collection(files["collection"], qrel_pids)
    qrels_missing_collection = sorted(qrel_pids.difference(matched_qrel_pids))
    report = {
        "input_files": {
            name: file_fingerprint(files[name], args.sha256)
            for name in ("collection", "queries_train", "queries_dev", "qrels_train", "qrels_dev")
        },
        "collection": collection_report,
        "queries": {"train": len(train_queries), "dev": len(dev_queries)},
        "qrels": {"train_qids": len(train_qrels), "dev_qids": len(dev_qrels),
                  "train_rows": sum(len(v) for v in train_qrels.values()),
                  "dev_rows": sum(len(v) for v in dev_qrels.values())},
        "checks": {"train_dev_query_overlap_count": len(qid_overlap),
                   "train_qrels_missing_query_count": len(train_missing),
                   "dev_qrels_missing_query_count": len(dev_missing),
                   "qrel_pid_count": len(qrel_pids),
                   "qrels_missing_collection_pid_count": len(qrels_missing_collection),
                   "qrels_missing_collection_pid_preview": qrels_missing_collection[:10]},
    }
    failures = []
    if qid_overlap:
        failures.append("train/dev query ID 有重叠")
    if train_missing:
        failures.append("train qrels 引用了不存在的 query")
    if dev_missing:
        failures.append("dev qrels 引用了不存在的 query")
    if qrels_missing_collection:
        failures.append("qrels 引用了 collection 中不存在的 pid")
    if report["collection"]["duplicate_pids"]:
        failures.append("collection 含重复 pid")
    report["passed"] = not failures
    report["failures"] = failures
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit("审计失败：" + "；".join(failures))


if __name__ == "__main__":
    main()
