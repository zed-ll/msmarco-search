"""从 embedding shards 构建 FAISS 索引，同时写入不可分离的 pid 映射。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import yaml


def load_shards(directory: Path):
    vector_paths = sorted(directory.glob("vectors_*.npy"))
    if not vector_paths:
        raise FileNotFoundError(f"未找到 embedding shards：{directory}")
    for vector_path in vector_paths:
        suffix = vector_path.name.replace("vectors_", "pids_")
        pid_path = directory / suffix
        if not pid_path.exists():
            raise FileNotFoundError(f"缺少映射文件：{pid_path}")
        vectors = np.load(vector_path).astype("float32")
        pids = np.load(pid_path, allow_pickle=True)
        if len(vectors) != len(pids):
            raise ValueError(f"{vector_path} 与 {pid_path} 行数不一致。")
        yield vectors, pids


def make_index(dim: int, cfg: dict):
    kind = str(cfg["index_type"]).lower()
    if kind == "flatip":
        return faiss.IndexFlatIP(dim)
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, int(cfg["hnsw_m"]), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = int(cfg["hnsw_ef_construction"])
        index.hnsw.efSearch = int(cfg["hnsw_ef_search"])
        return index
    if kind == "ivfpq":
        quantizer = faiss.IndexFlatIP(dim)
        return faiss.IndexIVFPQ(quantizer, dim, int(cfg["ivf_nlist"]), int(cfg["pq_m"]), 8, faiss.METRIC_INNER_PRODUCT)
    raise ValueError(f"未知 index_type：{kind}，可选 flatip / hnsw / ivfpq。")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--embedding-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard_iter = load_shards(Path(args.embedding_dir))
    first_vectors, first_pids = next(shard_iter)
    index = make_index(first_vectors.shape[1], cfg)
    all_pid_chunks = []

    # IVF-PQ 必须先用代表性样本训练 codebook，再 add 全量。
    if not index.is_trained:
        sample = [first_vectors]
        needed = int(cfg["train_sample_size"])
        for vectors, _pids in shard_iter:
            if sum(len(x) for x in sample) >= needed:
                break
            sample.append(vectors)
        train_vectors = np.concatenate(sample, axis=0)[:needed]
        index.train(train_vectors)
    # 无论是否需要 IVF 训练，都重新建立迭代器。否则 Flat/HNSW 会遗漏 first shard。
    shard_iter = load_shards(Path(args.embedding_dir))

    total = 0
    for vectors, pids in shard_iter:
        index.add(vectors)
        all_pid_chunks.append(pids)
        total += len(pids)
    pids = np.concatenate(all_pid_chunks)
    faiss.write_index(index, str(out / "index.faiss"))
    np.save(out / "pids.npy", pids, allow_pickle=True)
    manifest = {"index_type": cfg["index_type"], "dimension": int(index.d), "vectors": total,
                "ntotal": int(index.ntotal), "pid_mapping": "pids.npy"}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if index.ntotal != len(pids):
        raise RuntimeError("FAISS ntotal 与 pid 映射长度不一致，拒绝交付索引。")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
