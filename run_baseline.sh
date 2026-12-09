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
# 脚本留在前台等待；模型、GPU 工作进程和读图进程归入同一个进程组。
# Ctrl+C 一次结束整组任务，避免只停主进程、子进程继续占用 GPU。
set +m
setsid "$BASELINE_ROOT/.venv/bin/python" -u "$BASELINE_ROOT/run_baseline.py" "$@" &
BASELINE_PID=$!
echo "任务进程组：$BASELINE_PID；按 Ctrl+C 结束整套流程。"

stop_pipeline() {
    trap '' INT TERM HUP
    kill -TERM -- "-$BASELINE_PID"
    wait "$BASELINE_PID" || :
    exit 130
}

trap stop_pipeline INT TERM HUP
wait "$BASELINE_PID"
