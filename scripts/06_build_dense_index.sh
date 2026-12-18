#!/usr/bin/env bash
# 分片编码 collection → FAISS → Dense dev run → RRF 融合。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
EMBED_BATCH_SIZE="$(printenv EMBED_BATCH_SIZE 2>/dev/null || echo 128)"
EMBED_SHARD_SIZE="$(printenv EMBED_SHARD_SIZE 2>/dev/null || echo 100000)"
DENSE_HITS="$(printenv DENSE_HITS 2>/dev/null || echo 1000)"
RRF_K="$(printenv RRF_K 2>/dev/null || echo 60)"
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
CKPT="$ROOT/artifacts/checkpoints/dual_encoder/final"
EMB="$ROOT/artifacts/embeddings"
INDEX="$ROOT/artifacts/faiss"
mkdir -p "$EMB" "$INDEX" "$ROOT/artifacts/runs" "$ROOT/artifacts/reports"
python -m search_project.embed_corpus --checkpoint "$CKPT" --collection "$ROOT/data/raw/collection.tsv" --output-dir "$EMB" --batch-size "$EMBED_BATCH_SIZE" --shard-size "$EMBED_SHARD_SIZE" --fp16-output --resume
python -m search_project.build_faiss --config "$ROOT/configs/faiss.yaml" --embedding-dir "$EMB" --output-dir "$INDEX"
python -m search_project.retrieve_dense --checkpoint "$CKPT" --queries "$ROOT/data/raw/queries.dev.small.tsv" --faiss-index "$INDEX/index.faiss" --pids "$INDEX/pids.npy" --output "$ROOT/artifacts/runs/dense_dev.trec" --hits "$DENSE_HITS"
python -m search_project.rrf --runs "$ROOT/artifacts/runs/bm25_dev.trec" "$ROOT/artifacts/runs/dense_dev.trec" --output "$ROOT/artifacts/runs/rrf_dev.trec" --k "$RRF_K"
# Dev 评测用于调参与报告；最终成绩仍只来自冻结后的 TREC DL 2020。
python -m search_project.evaluate --qrels "$ROOT/data/raw/qrels.dev.small.tsv" --run "$ROOT/artifacts/runs/dense_dev.trec" --threshold 1 --cutoffs 10 100 1000 --output "$ROOT/artifacts/reports/dense_dev_metrics.json"
python -m search_project.evaluate --qrels "$ROOT/data/raw/qrels.dev.small.tsv" --run "$ROOT/artifacts/runs/rrf_dev.trec" --threshold 1 --cutoffs 10 100 1000 --output "$ROOT/artifacts/reports/rrf_dev_metrics.json"
python -m search_project.combine_metrics \
  --input "bm25=$ROOT/artifacts/reports/bm25_dev_metrics.json" \
  --input "dense=$ROOT/artifacts/reports/dense_dev_metrics.json" \
  --input "rrf=$ROOT/artifacts/reports/rrf_dev_metrics.json" \
  --output "$ROOT/artifacts/reports/dev_all_runs_metrics.json"
