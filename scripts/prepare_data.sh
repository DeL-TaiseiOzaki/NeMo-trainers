#!/bin/bash
# Data preparation script for NeMo-trainers
# Downloads datasets from HuggingFace and saves as local JSON
#
# Usage:
#   ./scripts/prepare_data.sh <dataset_name> [options...]
#
# Examples:
#   ./scripts/prepare_data.sh nvidia/OpenMathInstruct-2
#   ./scripts/prepare_data.sh squad --split train
#   ./scripts/prepare_data.sh nvidia/HelpSteer3 --output data/datasets/helpsteer3

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

show_help() {
    echo "Usage: $0 <dataset_name> [options...]"
    echo ""
    echo "Download dataset from HuggingFace and save as local JSON."
    echo ""
    echo "Arguments:"
    echo "  dataset_name    HuggingFace dataset name (e.g., nvidia/OpenMathInstruct-2)"
    echo ""
    echo "Options:"
    echo "  --split SPLIT       Dataset split to download (default: train)"
    echo "  --subset SUBSET     Dataset subset/config name"
    echo "  --output DIR        Output directory (default: data/datasets/<name>)"
    echo "  --max-samples N     Maximum number of samples to download"
    echo "  --seed SEED         Random seed for sampling (default: 42)"
    echo "  -h, --help          Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 nvidia/OpenMathInstruct-2"
    echo "  $0 gsm8k --subset main --split test"
    echo "  $0 squad --max-samples 10000"
}

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    show_help
    exit 0
fi

DATASET_NAME="$1"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo -e "${GREEN}=========================================="${NC}
echo "NeMo-Trainers Data Preparation"
echo -e "${GREEN}=========================================="${NC}
echo -e "Dataset: ${YELLOW}$DATASET_NAME${NC}"
echo "=========================================="

cd "$PROJECT_ROOT"

# Run Python data preparation script
python -m data.prepare "$DATASET_NAME" "$@"

echo ""
echo -e "${GREEN}=========================================="${NC}
echo "Data preparation completed!"
echo -e "${GREEN}=========================================="${NC}
