#!/bin/bash
# Checkpoint conversion script for NeMo-trainers
# Usage: ./scripts/convert.sh <conversion_type> [options...]
#
# Conversion types:
#   hf-to-megatron   - Convert Hugging Face checkpoint to Megatron format
#   megatron-to-hf   - Convert Megatron checkpoint to Hugging Face format
#   dcp-to-hf        - Convert DCP (Distributed Checkpoint) to Hugging Face format
#
# Examples:
#   ./scripts/convert.sh hf-to-megatron --model meta-llama/Llama-3.2-1B --output ./megatron_ckpt
#   ./scripts/convert.sh megatron-to-hf --ckpt ./megatron_ckpt --output ./hf_ckpt
#   ./scripts/convert.sh dcp-to-hf --config results/step_100/config.yaml --dcp-path results/step_100/policy/weights --output ./hf_ckpt

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

show_help() {
    echo "Usage: $0 <conversion_type> [options...]"
    echo ""
    echo "Checkpoint conversion using Megatron-Bridge."
    echo ""
    echo "Conversion types:"
    echo "  hf-to-megatron   - Convert Hugging Face checkpoint to Megatron format"
    echo "  megatron-to-hf   - Convert Megatron checkpoint to Hugging Face format"
    echo "  dcp-to-hf        - Convert DCP (Distributed Checkpoint) to Hugging Face format"
    echo ""
    echo "Examples:"
    echo "  $0 hf-to-megatron --model meta-llama/Llama-3.2-1B --output ./megatron_ckpt"
    echo "  $0 megatron-to-hf --ckpt ./megatron_ckpt --output ./hf_ckpt"
    echo "  $0 dcp-to-hf --config results/step_100/config.yaml \\"
    echo "              --dcp-path results/step_100/policy/weights \\"
    echo "              --output ./hf_ckpt"
}

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    show_help
    exit 0
fi

CONVERSION_TYPE="$1"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo -e "${GREEN}=========================================="
echo "NeMo-Trainers Checkpoint Conversion"
echo "==========================================${NC}"
echo -e "Conversion: ${YELLOW}$CONVERSION_TYPE${NC}"
echo "=========================================="

case $CONVERSION_TYPE in
    hf-to-megatron)
        echo -e "${GREEN}Converting Hugging Face -> Megatron...${NC}"
        cd "$PROJECT_ROOT/megatron-bridge"
        uv run python examples/conversion/convert_checkpoints.py \
            --direction hf_to_megatron \
            "$@"
        ;;

    megatron-to-hf)
        echo -e "${GREEN}Converting Megatron -> Hugging Face...${NC}"
        cd "$PROJECT_ROOT/megatron-bridge"
        uv run python examples/conversion/convert_checkpoints.py \
            --direction megatron_to_hf \
            "$@"
        ;;

    dcp-to-hf)
        echo -e "${GREEN}Converting DCP -> Hugging Face...${NC}"
        cd "$PROJECT_ROOT/nemo-rl"
        uv run python examples/converters/convert_dcp_to_hf.py "$@"
        ;;

    *)
        echo -e "${RED}Error: Unknown conversion type: $CONVERSION_TYPE${NC}"
        echo ""
        show_help
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=========================================="
echo "Conversion completed!"
echo "==========================================${NC}"
