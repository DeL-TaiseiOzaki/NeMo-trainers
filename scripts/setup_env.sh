#!/bin/bash
# Usage: source scripts/setup_env.sh

ROOT="$(dirname "${BASH_SOURCE[0]}")/.."
CUDNN="$ROOT/.venv/lib/python3.10/site-packages/nvidia/cudnn"

if [ -d "$CUDNN" ]; then
    export LD_LIBRARY_PATH="$CUDNN/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CPATH="$CUDNN/include${CPATH:+:$CPATH}"
fi
