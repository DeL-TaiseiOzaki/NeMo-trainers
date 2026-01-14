#!/bin/bash
# Usage: ./scripts/eval.sh <config.yaml> [overrides...]
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> [overrides...]}"
shift

cd "$(dirname "$0")/../submodules/nemo-rl"
uv run python examples/run_eval.py --config "$CONFIG" "$@"
