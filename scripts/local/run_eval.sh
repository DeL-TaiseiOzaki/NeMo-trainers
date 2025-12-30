#!/bin/bash
# Local evaluation script
set -euo pipefail

CONFIG_PATH=${1:?"Usage: $0 <config_path> [--checkpoint <path>] [overrides...]"}
shift

CHECKPOINT=""
OVERRIDES=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)
            CHECKPOINT="--checkpoint $2"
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
echo "Running Evaluation (Local)"
echo "Config: ${CONFIG_PATH}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "=========================================="

uv run src/nemo_trainers/evaluate.py --config "${CONFIG_PATH}" ${CHECKPOINT} ${OVERRIDES}
