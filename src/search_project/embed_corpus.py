"""将全量 collection 分片编码为向量和对应 pid。

分片而不是一次性 np.concatenate 的原因：884 万 passage 的 768 维向量本身就很大，
分片可断点续跑，且在磁盘空间不足时更容易定位、清理和恢复。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from .io import iter_collection
from .models import BiEncoder


def atomic_save_npy(path: Path, value: np.ndarray, allow_pickle: bool = False) -> None:
    """先写 partial 文件再原子替换，避免中断留下看似有效的 shard。"""
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=allow_pickle)
    temporary.replace(path)


def save_shard(output_dir: Path, shard_no: int, pids: list[str], vectors: list[np.ndarray], fp16: bool) -> None:
    if not pids:
        return
    if len(pids) != len(vectors):
        raise RuntimeError("embedding shard 的 pid 与 vector 数量不一致，拒绝写入。")
    dtype = np.float16 if fp16 else np.float32
    atomic_save_npy(output_dir / f"vectors_{shard_no:05d}.npy", np.asarray(vectors, dtype=dtype))
    atomic_save_npy(output_dir / f"pids_{shard_no:05d}.npy", np.asarray(pids, dtype=object), allow_pickle=True)


def collection_signature(collection: Path, checkpoint: str) -> dict:
    """轻量恢复合同：同一 collection 文件、同一 checkpoint 才可续跑。"""
    stat = collection.stat()
    return {
        "collection_path": str(collection.resolve()),
        "collection_size_bytes": stat.st_size,
        "collection_mtime_ns": stat.st_mtime_ns,
        "checkpoint": str(Path(checkpoint).resolve()),
    }


def discover_completed_shards(output_dir: Path) -> tuple[int, int]:
    """验证已有 shard 是 0..N 连续且 pid/vector 对齐，返回已完成文档数和下一个编号。"""
    vectors = sorted(output_dir.glob("vectors_*.npy"))
    completed = 0
    for expected_no, vector_path in enumerate(vectors):
        expected_name = f"vectors_{expected_no:05d}.npy"
        if vector_path.name != expected_name:
            raise RuntimeError(f"shard 编号不连续：期望 {expected_name}，实际 {vector_path.name}。")
        pid_path = output_dir / vector_path.name.replace("vectors_", "pids_")
        if not pid_path.exists():
            raise RuntimeError(f"已有向量 shard 缺少 pid 映射：{pid_path}")
        vector_array = np.load(vector_path, mmap_mode="r")
        pid_array = np.load(pid_path, allow_pickle=True)
        if len(vector_array) != len(pid_array):
            raise RuntimeError(f"已有 shard 行数不一致：{vector_path} 与 {pid_path}")
        completed += len(pid_array)
    return completed, len(vectors)


def write_state(path: Path, signature: dict, completed_passages: int, next_shard: int, finished: bool) -> None:
    state = {
        **signature,
        "completed_passages": completed_passages,
        "next_shard": next_shard,
        "finished": finished,
    }
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--shard-size", type=int, default=100000)
    parser.add_argument("--max-length", type=int, default=180)
    parser.add_argument("--fp16-output", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="只在 collection/checkpoint 合同一致且已有 shard 已验证时续跑。")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("全量 embedding 需要 CUDA GPU。")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    collection = Path(args.collection)
    signature = collection_signature(collection, args.checkpoint)
    state_path = output_dir / "embedding_state.json"
    completed_passages, shard_no = discover_completed_shards(output_dir)
    if completed_passages:
        if not args.resume:
            raise RuntimeError(
                f"{output_dir} 已有 {completed_passages} 条 embedding。为避免混入不同模型的向量，"
                "请使用新的 output-dir，或在确认合同一致后显式加 --resume。"
            )
        if not state_path.exists():
            raise RuntimeError("已有 shard 但缺少 embedding_state.json；为避免错误续跑，请使用新的 output-dir。")
        old_state = json.loads(state_path.read_text(encoding="utf-8"))
        for key, value in signature.items():
            if old_state.get(key) != value:
                raise RuntimeError(f"不能续跑：embedding_state.json 的 {key} 与本次输入不一致。")
        if old_state.get("completed_passages") != completed_passages or old_state.get("next_shard") != shard_no:
            raise RuntimeError("不能续跑：state 与 shard 实际数量不一致。请使用新的 output-dir。")
        if old_state.get("finished"):
            print(f"embedding 已完整存在：{output_dir}，共 {completed_passages} 条。")
            return
    elif state_path.exists():
        # 模型下载或首个 batch OOM 可能发生在首个 shard 之前；这种 0 进度 state 可安全重试。
        old_state = json.loads(state_path.read_text(encoding="utf-8"))
        clean_zero_state = (
            all(old_state.get(key) == value for key, value in signature.items())
            and old_state.get("completed_passages") == 0
            and old_state.get("next_shard") == 0
            and not old_state.get("finished")
        )
        if not clean_zero_state:
            raise RuntimeError("检测到无 shard 的异常 embedding_state.json；请使用新的 output-dir。")
    else:
        write_state(state_path, signature, completed_passages=0, next_shard=0, finished=False)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = BiEncoder(args.checkpoint).cuda().eval()
    pids, texts, vectors = [], [], []
    total = completed_passages
    skipped = 0

    def flush_batch():
        nonlocal texts, vectors
        if not texts:
            return
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        inputs = {key: value.cuda(non_blocking=True) for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            encoded = model.encode(inputs).float().cpu().numpy()
        vectors.extend(encoded)
        texts = []

    for pid, text in tqdm(iter_collection(collection), desc="encode corpus"):
        if skipped < completed_passages:
            skipped += 1
            continue
        pids.append(pid)
        texts.append(text)
        total += 1
        if len(texts) >= args.batch_size:
            flush_batch()
        if len(pids) >= args.shard_size:
            flush_batch()
            save_shard(output_dir, shard_no, pids, vectors, args.fp16_output)
            shard_no += 1
            write_state(state_path, signature, completed_passages=total, next_shard=shard_no, finished=False)
            pids, vectors = [], []
    if skipped != completed_passages:
        raise RuntimeError("collection 比已有 shard 更短，拒绝在不一致的数据上续跑。")
    flush_batch()
    if pids:
        save_shard(output_dir, shard_no, pids, vectors, args.fp16_output)
        shard_no += 1
        write_state(state_path, signature, completed_passages=total, next_shard=shard_no, finished=False)
    manifest = {
        "passages": total,
        "shards": shard_no,
        "checkpoint": args.checkpoint,
        "normalized": True,
        "output_dtype": "float16" if args.fp16_output else "float32",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_state(state_path, signature, completed_passages=total, next_shard=shard_no, finished=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
