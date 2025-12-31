#!/bin/bash
# Setup environment variables for NeMo-trainers
# Usage: source scripts/setup_env.sh

# Get the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# cuDNN paths for Megatron backend
# Check .venv first, then fall back to user's .local
VENV_CUDNN="$PROJECT_ROOT/.venv/lib/python3.10/site-packages/nvidia/cudnn"
LOCAL_CUDNN="$HOME/.local/lib/python3.10/site-packages/nvidia/cudnn"

if [ -d "$VENV_CUDNN" ]; then
    CUDNN_PATH="$VENV_CUDNN"
elif [ -d "$LOCAL_CUDNN" ]; then
    CUDNN_PATH="$LOCAL_CUDNN"
else
    CUDNN_PATH=""
fi

if [ -n "$CUDNN_PATH" ]; then
    export LD_LIBRARY_PATH="$CUDNN_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CPATH="$CUDNN_PATH/include${CPATH:+:$CPATH}"
    echo "cuDNN configured: $CUDNN_PATH"
else
    echo "Warning: cuDNN not found"
    echo "Install with: uv sync --extra megatron"
fi
