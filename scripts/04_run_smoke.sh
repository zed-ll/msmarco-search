#!/usr/bin/env bash
# 用官方数据固定小切片验证 I/O 和评测链路；它不是全量成绩。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
SMOKE_PASSAGES="$(printenv SMOKE_PASSAGES 2>/dev/null || echo 5000)"
SMOKE_QUERIES="$(printenv SMOKE_QUERIES 2>/dev/null || echo 100)"
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
mkdir -p "$ROOT/artifacts/smoke"
python -m search_project.smoke --collection "$ROOT/data/raw/collection.tsv" --queries "$ROOT/data/raw/queries.dev.small.tsv" --qrels "$ROOT/data/raw/qrels.dev.small.tsv" --output-dir "$ROOT/artifacts/smoke" --max-passages "$SMOKE_PASSAGES" --max-queries "$SMOKE_QUERIES"
