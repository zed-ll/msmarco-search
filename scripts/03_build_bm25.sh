#!/usr/bin/env bash
# Pyserini/Lucene 建 BM25。若 pyserini 需要 Java，请安装 JDK 21。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
DATA="$ROOT/data/raw"
ART="$ROOT/artifacts"
BM25_THREADS="$(printenv BM25_THREADS 2>/dev/null || echo 8)"
BM25_DEV_HITS="$(printenv BM25_DEV_HITS 2>/dev/null || echo 1000)"
# 训练集 run 只用于从排在前面的、未标注文档中选择 hard negatives。
# 100 条候选通常足够；如需更丰富的负例，可在服务器上显式调大此值。
BM25_TRAIN_HITS="$(printenv BM25_TRAIN_HITS 2>/dev/null || echo 100)"
mkdir -p "$ART/bm25_index" "$ART/runs" "$ART/reports"
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
# Pyserini 1.4 imports its optional OpenAI encoder even for pure Lucene BM25.
# Recent OpenAI SDKs reject a missing key during that unused import.  This is a
# non-secret local placeholder only; BM25 never calls an OpenAI API.
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-pyserini-bm25-placeholder}"

python -m search_project.tsv_to_jsonl --collection "$DATA/collection.tsv" --output-dir "$ROOT/data/processed/collection_jsonl"
python -m pyserini.index.lucene --collection JsonCollection --input "$ROOT/data/processed/collection_jsonl" --index "$ART/bm25_index" --generator DefaultLuceneDocumentGenerator --threads "$BM25_THREADS" --storeRaw
# With Pyserini 1.4, a local .tsv is detected automatically as qid<TAB>query.
python -m pyserini.search.lucene --index "$ART/bm25_index" --topics "$DATA/queries.dev.small.tsv" --output "$ART/runs/bm25_dev.trec" --output-format trec --hits "$BM25_DEV_HITS" --batch-size 36 --threads "$BM25_THREADS"
# 当前 MS MARCO dev qrels 的正例标签是 1；不能误设为 2，否则 Recall/MRR 会恒为 0。
python -m search_project.evaluate --qrels "$DATA/qrels.dev.small.tsv" --run "$ART/runs/bm25_dev.trec" --threshold 1 --cutoffs 10 100 1000 --output "$ART/reports/bm25_dev_metrics.json"
# 下游 05_train_dual_encoder.sh 依赖这个真实训练 query 的 BM25 run 构造 hard negatives。
python -m pyserini.search.lucene --index "$ART/bm25_index" --topics "$DATA/queries.train.tsv" --output "$ART/runs/bm25_train.trec" --output-format trec --hits "$BM25_TRAIN_HITS" --batch-size 36 --threads "$BM25_THREADS"
