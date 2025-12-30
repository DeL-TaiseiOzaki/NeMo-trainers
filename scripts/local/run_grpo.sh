#!/bin/bash
# Local GRPO training script
set -euo pipefail

CONFIG_PATH=${1:?"Usage: $0 <config_path> [overrides...]"}
shift
OVERRIDES="$@"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

echo "=========================================="
echo "Running GRPO Training (Local)"
echo "Config: ${CONFIG_PATH}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "=========================================="

uv run src/nemo_trainers/grpo.py --config "${CONFIG_PATH}" ${OVERRIDES}
