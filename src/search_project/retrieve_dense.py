"""使用训练后的双塔和 FAISS 写标准 TREC dense run。"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoTokenizer

from .io import load_pairs, write_trec_run
from .models import BiEncoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--faiss-index", required=True)
    parser.add_argument("--pids", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hits", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-query-length", type=int, default=32)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Dense 检索编码需要 CUDA。")
    index = faiss.read_index(args.faiss_index)
    pids = np.load(args.pids, allow_pickle=True)
    if index.ntotal != len(pids):
        raise RuntimeError("索引与 pid 映射长度不一致；请重新建索引。")
    queries = load_pairs(args.queries)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = BiEncoder(args.checkpoint).cuda().eval()
    rows = []
    query_items = list(queries.items())
    for start in range(0, len(query_items), args.batch_size):
        batch_items = query_items[start:start + args.batch_size]
        batch = tokenizer([text for _qid, text in batch_items], padding=True, truncation=True,
                          max_length=args.max_query_length, return_tensors="pt")
        batch = {key: value.cuda() for key, value in batch.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            vectors = model.encode(batch).float().cpu().numpy()
        scores, rows_idx = index.search(vectors, args.hits)
        for (qid, _text), score_row, idx_row in zip(batch_items, scores, rows_idx):
            ranked = [(str(pids[idx]), float(score)) for score, idx in zip(score_row, idx_row) if idx >= 0]
            rows.append((qid, ranked))
    write_trec_run(rows, args.output, tag="dense")
    print(f"Dense run 已写入：{args.output}")


if __name__ == "__main__":
    main()
