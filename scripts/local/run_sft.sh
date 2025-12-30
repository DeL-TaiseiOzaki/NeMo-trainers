#!/bin/bash
# Local SFT training script
set -euo pipefail

CONFIG_PATH=${1:?"Usage: $0 <config_path> [--backend nemo_rl|megatron] [overrides...]"}
shift

BACKEND="nemo_rl"
OVERRIDES=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --backend)
            BACKEND="$2"
            shift 2
            ;;
        *)
            OVERRIDES="${OVERRIDES} $1"
            shift
            ;;
    esac
done

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

echo "=========================================="
echo "Running SFT Training (Local)"
echo "Config: ${CONFIG_PATH}"
echo "Backend: ${BACKEND}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "=========================================="

uv run src/nemo_trainers/sft.py --config "${CONFIG_PATH}" --backend "${BACKEND}" ${OVERRIDES}
