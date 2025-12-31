#!/bin/bash
# Evaluation launcher for NeMo-trainers
# Usage: ./scripts/eval.sh <config> [overrides...]
#
# Examples:
#   ./scripts/eval.sh configs/eval_math.yaml
#   ./scripts/eval.sh configs/eval_math.yaml generation.model_name=outputs/checkpoints/grpo/final

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

show_help() {
    echo "Usage: $0 <config> [overrides...]"
    echo ""
    echo "Runs model evaluation using NeMo RL's evaluation framework."
    echo ""
    echo "Examples:"
    echo "  $0 configs/eval_math.yaml"
    echo "  $0 configs/eval_math.yaml generation.model_name=path/to/model"
}

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    show_help
    exit 0
fi

CONFIG="$1"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Handle relative and absolute config paths
if [[ "$CONFIG" == /* ]]; then
    CONFIG_PATH="$CONFIG"
else
    CONFIG_PATH="$PROJECT_ROOT/$CONFIG"
fi

# Check config exists
if [[ ! -f "$CONFIG_PATH" ]]; then
    echo -e "${RED}Error: Config file not found: $CONFIG_PATH${NC}"
    exit 1
fi

echo -e "${GREEN}=========================================="
echo "NeMo-Trainers Evaluation"
echo "==========================================${NC}"
echo -e "Config: ${YELLOW}$CONFIG_PATH${NC}"
if [[ $# -gt 0 ]]; then
    echo -e "Overrides: ${YELLOW}$*${NC}"
fi
echo "=========================================="

cd "$PROJECT_ROOT/nemo-rl"
uv run python examples/run_eval.py --config "$CONFIG_PATH" "$@"

echo ""
echo -e "${GREEN}=========================================="
echo "Evaluation completed!"
echo "==========================================${NC}"
