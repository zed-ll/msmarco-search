"""将官方 collection.tsv 转成 Pyserini JsonCollection 格式。

按照分片输出，避免生成一个超大的单文件，也便于中断后定位问题。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import iter_collection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--docs-per-shard", type=int, default=200_000)
    args = parser.parse_args()
    if args.docs_per_shard <= 0:
        raise ValueError("docs-per-shard 必须大于 0。")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_no, in_shard, total = 0, 0, 0
    handle = None
    try:
        for pid, contents in iter_collection(args.collection):
            if handle is None or in_shard >= args.docs_per_shard:
                if handle:
                    handle.close()
                shard_path = out_dir / f"collection_{shard_no:04d}.jsonl"
                handle = shard_path.open("w", encoding="utf-8")
                shard_no += 1
                in_shard = 0
            # JsonCollection 约定 id 字段保留原 passage ID，不能改成数组行号。
            handle.write(json.dumps({"id": pid, "contents": contents}, ensure_ascii=False) + "\n")
            in_shard += 1
            total += 1
    finally:
        if handle:
            handle.close()
    # JsonCollection scans every file under --input.  Keeping a metadata JSON
    # alongside the JSONL shards would make Lucene try to index it as a document
    # and fail because it deliberately has no passage `id`.  Keep the manifest
    # next to (not inside) the input directory instead.
    manifest = out_dir.parent / f"{out_dir.name}_manifest.json"
    manifest.write_text(json.dumps({"documents": total, "shards": shard_no}, indent=2), encoding="utf-8")
    print(f"转换完成：{total} passage，{shard_no} 个 JSONL shard。")


if __name__ == "__main__":
    main()
