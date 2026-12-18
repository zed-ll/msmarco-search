#!/usr/bin/env python3
"""Audit why some train qrels qids produced no triples.

Expected: qrels.train has 502,939 qids with positive labels, triples cover
502,930 unique qids. This script finds the missing 9, checks whether they exist
in queries.train.tsv and in the BM25 train run, and classifies the reason.
It is evidence only; it never mutates data or artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from search_project.io import iter_grouped_trec_run, load_pairs, load_qrels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="data/raw/queries.train.tsv")
    parser.add_argument("--qrels", default="data/raw/qrels.train.tsv")
    parser.add_argument("--run", default="artifacts/runs/bm25_train.trec")
    parser.add_argument("--triples-dir", default="artifacts/triples/train")
    parser.add_argument("--out", default="artifacts/reports/triples_coverage_audit.json")
    args = parser.parse_args()

    queries = load_pairs(args.queries)
    qrels = load_qrels(args.qrels)
    qids_with_positive = sorted(
        {qid for qid, judged in qrels.items() if any(rel >= 1 for rel in judged.values())}
    )
    triple_qids: set[str] = set()
    for path in sorted(Path(args.triples_dir).glob("part-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                if raw.strip():
                    triple_qids.add(json.loads(raw)["qid"])
    missing = sorted(set(qids_with_positive) - triple_qids)

    details: dict[str, dict] = {}
    for qid in missing:
        in_queries = qid in queries
        text = queries.get(qid)
        details[qid] = {
            "in_queries_train": in_queries,
            "query_text": text if in_queries else None,
            "empty_query_text": bool(in_queries and text is not None and not text.strip()),
            "positives_in_qrels": len([pid for pid, rel in qrels[qid].items() if rel >= 1]),
        }

    wanted = set(missing)
    run_hits: dict[str, int] = {}
    for qid, ranked, _offset in iter_grouped_trec_run(args.run):
        if qid in wanted:
            run_hits[qid] = len(ranked)
    for qid in missing:
        details[qid]["bm25_train_run_hits"] = run_hits.get(qid, 0)

    report = {
        "qrels_train_qids": len(qrels),
        "qids_with_positive_label": len(qids_with_positive),
        "triples_unique_qids": len(triple_qids),
        "missing_qids": missing,
        "missing_count": len(missing),
        "details": details,
        "classification": {
            "not_in_queries_train": [
                qid for qid in missing if not details[qid]["in_queries_train"]
            ],
            "empty_query_text": [
                qid
                for qid in missing
                if details[qid]["in_queries_train"] and details[qid]["empty_query_text"]
            ],
            "no_bm25_hits": [
                qid
                for qid in missing
                if details[qid]["in_queries_train"]
                and not details[qid]["empty_query_text"]
                and run_hits.get(qid, 0) == 0
            ],
            "hits_but_no_negative_candidates": [
                qid for qid in missing if run_hits.get(qid, 0) > 0
            ],
        },
        "note": (
            "triples are built from BM25 top-100 after excluding qrels positives "
            "(negatives-per-query=1). Classification above states the exact reason "
            "for every missing qid; nothing is silently ignored."
        ),
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
