#!/usr/bin/env bash
# 最终 TREC 测试：先核验冻结清单，再生成 BM25 / Dense / RRF run，最后才读取 qrels。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
# See 03_build_bm25.sh: this harmless placeholder avoids Pyserini's unused
# OpenAI encoder import failing under recent OpenAI SDKs. It is never sent.
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-pyserini-bm25-placeholder}"
MANIFEST="$ROOT/artifacts/frozen_manifest.json"
if [[ ! -f "$MANIFEST" ]]; then
  echo "拒绝执行：缺少 artifacts/frozen_manifest.json。请先记录冻结配置。" >&2
  exit 2
fi
python -m search_project.freeze verify --manifest "$MANIFEST"
TREC_HITS="$(python -m search_project.freeze get --manifest "$MANIFEST" --key trec_hits)"
RRF_K="$(python -m search_project.freeze get --manifest "$MANIFEST" --key rrf_k)"
THRESHOLD="$(python -m search_project.freeze get --manifest "$MANIFEST" --key binary_threshold)"
if [[ "$THRESHOLD" != "2" ]]; then
  echo "拒绝执行：TREC passage 的 binary_threshold 必须被冻结为 2，不可临时修改。" >&2
  exit 2
fi
DATA="$ROOT/data/raw"
RUNS="$ROOT/artifacts/runs"
REPORTS="$ROOT/artifacts/reports"
mkdir -p "$RUNS" "$REPORTS"

# 三个阶段都只依赖冻结清单中的索引、模型和 topics；这里尚不读取 qrels。
python -m pyserini.search.lucene --index "$ROOT/artifacts/bm25_index" --topics "$DATA/queries.trec-dl-2020.tsv" --output "$RUNS/bm25_trec2020.trec" --output-format trec --hits "$TREC_HITS" --batch-size 36 --threads "${BM25_THREADS:-8}"
python -m search_project.retrieve_dense --checkpoint "$ROOT/artifacts/checkpoints/dual_encoder/final" --queries "$DATA/queries.trec-dl-2020.tsv" --faiss-index "$ROOT/artifacts/faiss/index.faiss" --pids "$ROOT/artifacts/faiss/pids.npy" --output "$RUNS/dense_trec2020.trec" --hits "$TREC_HITS"
python -m search_project.rrf --runs "$RUNS/bm25_trec2020.trec" "$RUNS/dense_trec2020.trec" --output "$RUNS/rrf_trec2020.trec" --k "$RRF_K"

# TREC passage qrels 的 rel=1 仅表示 Related；二值 Recall/MRR 固定使用 rel >= 2。
# nDCG 始终使用原始 0/1/2/3 分级标签。阈值不是调参对象。
for stage in bm25 dense rrf; do
  python -m search_project.evaluate \
    --qrels "$DATA/qrels.trec-dl-2020.tsv" \
    --run "$RUNS/${stage}_trec2020.trec" \
    --threshold "$THRESHOLD" \
    --cutoffs 10 100 1000 \
    --output "$REPORTS/${stage}_trec2020_metrics.json"
done
python -m search_project.combine_metrics \
  --input "bm25=$REPORTS/bm25_trec2020_metrics.json" \
  --input "dense=$REPORTS/dense_trec2020_metrics.json" \
  --input "rrf=$REPORTS/rrf_trec2020_metrics.json" \
  --output "$REPORTS/trec2020_all_runs_metrics.json"
