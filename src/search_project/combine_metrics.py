"""把分阶段评测 JSON 合并成一份可审计的多阶段结果文件。

合并时不重新计算指标，只保留每个阶段的原始评测输出；同时检查各阶段的
被测 qid 数和二值相关性阈值是否一致，避免把不同口径的结果拼进同一张表。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def combine(metrics_by_stage: dict[str, dict]) -> dict:
    """合并已评测阶段，并验证关键协议字段一致。"""
    if not metrics_by_stage:
        raise ValueError("至少需要一个阶段的评测结果。")
    thresholds = {
        stage: metrics.get("binary_relevance_threshold")
        for stage, metrics in metrics_by_stage.items()
    }
    qid_counts = {
        stage: metrics.get("evaluated_qids")
        for stage, metrics in metrics_by_stage.items()
    }
    known_thresholds = {value for value in thresholds.values() if value is not None}
    known_qid_counts = {value for value in qid_counts.values() if value is not None}
    if len(known_thresholds) > 1:
        raise ValueError(f"各阶段二值阈值不一致：{thresholds}")
    if len(known_qid_counts) > 1:
        raise ValueError(f"各阶段评测 qid 数不一致：{qid_counts}")
    return {
        "protocol": "msmarco-per-stage-eval-v1",
        "stages": metrics_by_stage,
        "binary_relevance_threshold": next(iter(known_thresholds), None),
        "evaluated_qids": next(iter(known_qid_counts), None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="合并若干阶段的检索评测 JSON。")
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="阶段名=评测 JSON 路径，可重复传入。",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metrics: dict[str, dict] = {}
    for item in args.input:
        if "=" not in item:
            raise ValueError(f"--input 应为 stage=path，实际为：{item}")
        stage, raw_path = item.split("=", 1)
        stage = stage.strip()
        if not stage or not raw_path:
            raise ValueError(f"--input 的阶段名和路径都不能为空：{item}")
        if stage in metrics:
            raise ValueError(f"重复的阶段名：{stage}")
        path = Path(raw_path)
        metrics[stage] = json.loads(path.read_text(encoding="utf-8"))
    combined = combine(metrics)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(combined, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
