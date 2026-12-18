#!/usr/bin/env bash
# BM25 hard negatives → 分片 triples → 可恢复的双塔训练。
# 只能用基础预训练模型做自训版本；不要换成已 MS MARCO 微调的公开 checkpoint。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
NEGATIVES_PER_QUERY="$(printenv NEGATIVES_PER_QUERY 2>/dev/null || echo 1)"
TRIPLES_RECORDS_PER_SHARD="$(printenv TRIPLES_RECORDS_PER_SHARD 2>/dev/null || echo 50000)"
# 当前双塔训练器每行只消费 negatives[0]；明确拒绝 >1，避免配置被静默忽略。
if [[ "$NEGATIVES_PER_QUERY" != "1" ]]; then
  echo "NEGATIVES_PER_QUERY 当前只支持 1；训练器尚未实现多负例消费。" >&2
  exit 2
fi
# 模型与 tokenizer 缓存必须在数据盘，避免占满只有 30 GB 的系统盘。
export HF_HOME="${HF_HOME:-$HOME/autodl-tmp/hf-cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
TRIPLES_DIR="$ROOT/artifacts/triples/train"
CHECKPOINT_DIR="$ROOT/artifacts/checkpoints/dual_encoder"
mkdir -p "$TRIPLES_DIR" "$CHECKPOINT_DIR" "$HF_HOME"

# --resume 让挖掘器忽略未完成 .partial 分片并从已落盘的 state 继续。
python -m search_project.negative_mining \
  --queries "$ROOT/data/raw/queries.train.tsv" \
  --qrels "$ROOT/data/raw/qrels.train.tsv" \
  --collection "$ROOT/data/raw/collection.tsv" \
  --run "$ROOT/artifacts/runs/bm25_train.trec" \
  --output-dir "$TRIPLES_DIR" \
  --records-per-shard "$TRIPLES_RECORDS_PER_SHARD" \
  --negatives-per-query "$NEGATIVES_PER_QUERY" \
  --resume

TRAIN_RESUME_ARGS=()
if [ "${DUAL_TRAIN_RESUME:-0}" = "1" ]; then
  TRAIN_RESUME_ARGS+=(--resume)
fi
python -m search_project.train_dual_encoder \
  --config "$ROOT/configs/dual_encoder.yaml" \
  --triples-dir "$TRIPLES_DIR" \
  --output-dir "$CHECKPOINT_DIR" \
  "${TRAIN_RESUME_ARGS[@]}"
