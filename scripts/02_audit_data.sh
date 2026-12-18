#!/usr/bin/env bash
# 数据审计必须在训练前通过。输出 JSON 可作为实验证据的一部分。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
mkdir -p "$ROOT/artifacts/audits"
python -m search_project.audit --config "$ROOT/configs/data.yaml" --sha256 --output "$ROOT/artifacts/audits/msmarco_audit.json"
