"""真实官方小切片 smoke test。

它故意只做朴素 token overlap 检索，目的是验证 collection/query/qrels/run/evaluate
能够端到端闭环，而非获得有意义的检索分数。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .evaluate import evaluate_run
from .io import iter_collection, load_pairs, load_qrels, write_trec_run


def tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-passages", type=int, default=5000)
    parser.add_argument("--max-queries", type=int, default=100)
    args = parser.parse_args()
    if args.max_passages <= 0 or args.max_queries <= 0:
        raise ValueError("smoke 的 max 参数必须为正数。")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    passages = []
    for index, (pid, text) in enumerate(iter_collection(args.collection), start=1):
        passages.append((pid, tokens(text)))
        if index >= args.max_passages:
            break
    query_map = load_pairs(args.queries)
    selected_queries = list(query_map.items())[: args.max_queries]
    ranked = []
    for qid, query in selected_queries:
        q_tokens = tokens(query)
        scores = [(pid, float(len(q_tokens.intersection(passage_tokens)))) for pid, passage_tokens in passages]
        ranked.append((qid, sorted(scores, key=lambda item: (-item[1], item[0]))[:100]))
    run_path = out_dir / "token_overlap_smoke.trec"
    write_trec_run(ranked, run_path, tag="smoke")
    all_qrels = load_qrels(args.qrels)
    qrels = {qid: all_qrels[qid] for qid, _query in selected_queries if qid in all_qrels}
    # MS MARCO dev 的官方正例标签为 1。这里与正式 dev 评测保持一致。
    metrics = evaluate_run(qrels, {qid: rows for qid, rows in ranked}, [10, 100], binary_threshold=1)
    metrics["warning"] = "这是官方数据小切片的 I/O smoke test，不是全量或最终结果。"
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
