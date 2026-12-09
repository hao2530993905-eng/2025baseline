#!/usr/bin/env bash
# 固定使用本目录的兼容环境，四卡分配由 Python 启动器完成。
set -euo pipefail
BASELINE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# 作者发布的 OSNet 检查点包含 numpy 标量，兼容新版 PyTorch 的加载默认值。
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLBACKEND=Agg
exec "$BASELINE_ROOT/.venv/bin/python" -u "$BASELINE_ROOT/run_baseline.py" "$@"
