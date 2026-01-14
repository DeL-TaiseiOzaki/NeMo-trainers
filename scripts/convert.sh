#!/bin/bash
# Usage: ./scripts/convert.sh <type> [options...]
# Types: hf-to-megatron, megatron-to-hf, dcp-to-hf
set -euo pipefail

TYPE="${1:?Usage: $0 <hf-to-megatron|megatron-to-hf|dcp-to-hf> [options...]}"
shift

ROOT="$(dirname "$0")/.."

case $TYPE in
    hf-to-megatron|megatron-to-hf)
        cd "$ROOT/submodules/megatron-bridge"
        uv run python examples/conversion/convert_checkpoints.py --direction "${TYPE//-/_}" "$@"
        ;;
    dcp-to-hf)
        cd "$ROOT/submodules/nemo-rl"
        uv run python examples/converters/convert_dcp_to_hf.py "$@"
        ;;
    *)
        echo "Unknown type: $TYPE" >&2
        exit 1
        ;;
esac
