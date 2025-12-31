#!/bin/bash
# Universal training launcher for NeMo-trainers
# Usage: ./scripts/train.sh <algorithm> <config> [--backend <backend>] [overrides...]
#
# Examples:
#   ./scripts/train.sh grpo configs/grpo_qwen2.5_1.5b_math.yaml
#   ./scripts/train.sh sft configs/sft_llama3_8b.yaml
#   ./scripts/train.sh sft configs/sft_llama3_8b.yaml --backend automodel
#   ./scripts/train.sh pretrain configs/pretrain_llama3_8b.yaml --backend automodel
#   ./scripts/train.sh grpo configs/grpo_qwen2.5_1.5b_math.yaml cluster.gpus_per_node=4

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

show_help() {
    echo "Usage: $0 <algorithm> <config> [--backend <backend>] [overrides...]"
    echo ""
    echo "Algorithms:"
    echo "  Post-training (NeMo RL):"
    echo "    grpo      - Group Relative Policy Optimization"
    echo "    dpo       - Direct Preference Optimization"
    echo "    sft       - Supervised Fine-Tuning"
    echo "    rm        - Reward Model training"
    echo "    distill   - Knowledge Distillation"
    echo ""
    echo "  Pre-training:"
    echo "    pretrain  - Continued pre-training (requires --backend)"
    echo ""
    echo "Backends (for sft/pretrain):"
    echo "    nemo-rl   - NeMo RL (default for sft)"
    echo "    automodel - NeMo AutoModel (DTensor-based)"
    echo "    megatron  - Megatron-Bridge (Megatron Core-based)"
    echo ""
    echo "Examples:"
    echo "  $0 grpo configs/grpo_qwen2.5_1.5b_math.yaml"
    echo "  $0 sft configs/sft_llama3_8b.yaml --backend automodel"
    echo "  $0 pretrain configs/pretrain_llama3_8b.yaml --backend automodel"
    echo "  $0 grpo configs/grpo_qwen2.5_1.5b_math.yaml cluster.gpus_per_node=4"
}

if [[ $# -lt 2 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    show_help
    exit 0
fi

ALGORITHM="$1"
CONFIG="$2"
shift 2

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

# Parse --backend flag
BACKEND="nemo-rl"
REMAINING_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --backend)
            BACKEND="$2"
            shift 2
            ;;
        *)
            REMAINING_ARGS+=("$1")
            shift
            ;;
    esac
done

echo -e "${GREEN}=========================================="
echo "NeMo-Trainers"
echo "==========================================${NC}"
echo -e "Algorithm: ${YELLOW}$ALGORITHM${NC}"
echo -e "Backend:   ${YELLOW}$BACKEND${NC}"
echo -e "Config:    ${YELLOW}$CONFIG_PATH${NC}"
if [[ ${#REMAINING_ARGS[@]} -gt 0 ]]; then
    echo -e "Overrides: ${YELLOW}${REMAINING_ARGS[*]}${NC}"
fi
echo "=========================================="

case $ALGORITHM in
    # === NeMo RL (Post-training) ===
    grpo)
        echo -e "${GREEN}Running GRPO with NeMo RL...${NC}"
        cd "$PROJECT_ROOT/nemo-rl"
        uv run python examples/run_grpo_math.py --config "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
        ;;

    dpo)
        echo -e "${GREEN}Running DPO with NeMo RL...${NC}"
        cd "$PROJECT_ROOT/nemo-rl"
        uv run python examples/run_dpo.py --config "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
        ;;

    rm)
        echo -e "${GREEN}Running Reward Model training with NeMo RL...${NC}"
        cd "$PROJECT_ROOT/nemo-rl"
        uv run python examples/run_rm.py --config "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
        ;;

    distill)
        echo -e "${GREEN}Running Distillation with NeMo RL...${NC}"
        cd "$PROJECT_ROOT/nemo-rl"
        uv run python examples/run_distillation_math.py --config "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
        ;;

    # === SFT (Multiple backends) ===
    sft)
        case $BACKEND in
            nemo-rl)
                echo -e "${GREEN}Running SFT with NeMo RL...${NC}"
                cd "$PROJECT_ROOT/nemo-rl"
                uv run python examples/run_sft.py --config "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
                ;;
            automodel)
                echo -e "${GREEN}Running SFT with AutoModel...${NC}"
                cd "$PROJECT_ROOT/nemo-automodel"
                uv run python examples/llm_finetune/finetune.py -c "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
                ;;
            megatron)
                echo -e "${GREEN}Running SFT with Megatron-Bridge...${NC}"
                cd "$PROJECT_ROOT/megatron-bridge"
                # Use recipe-based approach
                uv run python -c "
from megatron.bridge.training.finetune import finetune
from omegaconf import OmegaConf
cfg = OmegaConf.load('$CONFIG_PATH')
finetune(cfg)
" "${REMAINING_ARGS[@]}"
                ;;
            *)
                echo -e "${RED}Error: Unknown backend for SFT: $BACKEND${NC}"
                echo "Available: nemo-rl, automodel, megatron"
                exit 1
                ;;
        esac
        ;;

    # === Pre-training ===
    pretrain)
        case $BACKEND in
            automodel)
                echo -e "${GREEN}Running Pre-training with AutoModel...${NC}"
                cd "$PROJECT_ROOT/nemo-automodel"
                uv run python examples/llm_pretrain/pretrain.py -c "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
                ;;
            megatron)
                echo -e "${GREEN}Running Pre-training with Megatron-Bridge...${NC}"
                cd "$PROJECT_ROOT/megatron-bridge"
                uv run python -c "
from megatron.bridge.training.pretrain import pretrain
from omegaconf import OmegaConf
cfg = OmegaConf.load('$CONFIG_PATH')
pretrain(cfg)
" "${REMAINING_ARGS[@]}"
                ;;
            nemo-rl)
                echo -e "${RED}Error: Pre-training is not supported with NeMo RL backend${NC}"
                echo "Use --backend automodel or --backend megatron"
                exit 1
                ;;
            *)
                echo -e "${RED}Error: Unknown backend for pretrain: $BACKEND${NC}"
                echo "Available: automodel, megatron"
                exit 1
                ;;
        esac
        ;;

    # === Evaluation ===
    eval)
        echo -e "${GREEN}Running Evaluation with NeMo RL...${NC}"
        cd "$PROJECT_ROOT/nemo-rl"
        uv run python examples/run_eval.py --config "$CONFIG_PATH" "${REMAINING_ARGS[@]}"
        ;;

    *)
        echo -e "${RED}Error: Unknown algorithm: $ALGORITHM${NC}"
        echo ""
        show_help
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=========================================="
echo "Training completed!"
echo "==========================================${NC}"
