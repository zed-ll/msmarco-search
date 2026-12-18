"""Reciprocal Rank Fusion：融合排名，不直接相加异构检索分数。"""

from __future__ import annotations

import argparse
from collections import defaultdict

from .io import load_trec_run, write_trec_run


def fuse(runs: list[dict[str, list[tuple[str, float]]]], k: int = 60) -> dict[str, list[tuple[str, float]]]:
    scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for run in runs:
        for qid, ranked in run.items():
            for rank, (pid, _score) in enumerate(ranked, start=1):
                scores[qid][pid] += 1.0 / (k + rank)
    return {qid: sorted(values.items(), key=lambda item: (-item[1], item[0])) for qid, values in scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=60)
    args = parser.parse_args()
    if args.k <= 0:
        raise ValueError("RRF k 必须为正数。")
    merged = fuse([load_trec_run(path) for path in args.runs], args.k)
    write_trec_run(sorted(merged.items()), args.output, tag="rrf")
    print(f"已写入 {args.output}，共 {len(merged)} 个 query。")


if __name__ == "__main__":
    main()
