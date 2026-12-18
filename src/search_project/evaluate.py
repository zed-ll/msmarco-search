"""统一检索评测：Recall、MRR、nDCG。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

from .io import load_qrels, load_trec_run


def dcg(relevances: Iterable[int]) -> float:
    """使用 trec_eval ndcg_cut 的线性 gain=rel 计算 DCG。"""
    return sum(rel / math.log2(position + 1) for position, rel in enumerate(relevances, start=1))


def evaluate_run(qrels: Dict[str, Dict[str, int]], run: Dict[str, List[tuple[str, float]]], cutoffs: List[int], binary_threshold: int) -> dict:
    """对有 qrels 的 qid 做宏平均，MRR 用二值阈值，nDCG 用分级标签。"""
    if not qrels:
        raise ValueError("qrels 为空，无法评测。")
    results = {}
    for k in cutoffs:
        recalls, mrrs, ndcgs = [], [], []
        for qid, judged in qrels.items():
            ranked = [pid for pid, _score in run.get(qid, [])[:k]]
            relevant = {pid for pid, rel in judged.items() if rel >= binary_threshold}
            if relevant:
                recalls.append(len(set(ranked).intersection(relevant)) / len(relevant))
                first = next((rank for rank, pid in enumerate(ranked, 1) if pid in relevant), None)
                mrrs.append(0.0 if first is None else 1.0 / first)
            observed = [judged.get(pid, 0) for pid in ranked]
            ideal = sorted(judged.values(), reverse=True)[:k]
            ideal_dcg = dcg(ideal)
            ndcgs.append(dcg(observed) / ideal_dcg if ideal_dcg else 0.0)
        results[f"Recall@{k}"] = sum(recalls) / len(recalls) if recalls else 0.0
        results[f"MRR@{k}"] = sum(mrrs) / len(mrrs) if mrrs else 0.0
        results[f"nDCG@{k}"] = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
    results.update({"evaluated_qids": len(qrels), "run_qids": len(run), "binary_relevance_threshold": binary_threshold})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--threshold", type=int, default=2)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metrics = evaluate_run(load_qrels(args.qrels), load_trec_run(args.run), args.cutoffs, args.threshold)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
