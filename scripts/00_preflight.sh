#!/usr/bin/env bash
# 在任何下载或训练前执行。它只检查环境，不修改数据。
set -euo pipefail

echo "===== GPU / Driver ====="
nvidia-smi || { echo "未发现可用 NVIDIA GPU；请检查实例和驱动。" >&2; exit 1; }
echo
echo "===== Disk ====="
df -h .
echo
echo "===== Java (Pyserini / Lucene) ====="
if command -v java >/dev/null 2>&1; then
  java -version
else
  echo "未发现 Java。Pyserini/Lucene 需要 JDK 21，请先安装后再运行 BM25 阶段。" >&2
  exit 1
fi
echo
echo "===== Python / PyTorch ====="
python - <<'PY'
import sys
try:
    import torch
except Exception as exc:
    raise SystemExit(f"无法导入 torch：{exc}")
import importlib.util
missing_packages = []
for package in ("faiss", "pyserini"):
    available = importlib.util.find_spec(package) is not None
    print(f"{package}:", "installed" if available else "NOT INSTALLED")
    if not available:
        missing_packages.append(package)
if missing_packages:
    raise SystemExit(f"缺少依赖：{', '.join(missing_packages)}。请先安装 requirements.txt。")
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM GiB:", round(props.total_memory / 1024**3, 2))
PY

echo
echo "预检完成。下一步：确认 configs/data.yaml 后执行 scripts/01_download_data.sh。"
