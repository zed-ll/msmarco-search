#!/usr/bin/env bash
# 从 configs/data.yaml 的官方 URL 下载数据，curl 支持断点续传。
set -euo pipefail
ROOT="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$(printenv PYTHONPATH 2>/dev/null || true)"
python -m search_project.download --config "$ROOT/configs/data.yaml" --extract
