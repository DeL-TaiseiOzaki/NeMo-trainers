#!/bin/bash
#SBATCH --job-name=synthesize
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/slurm-synth-%j.out
#SBATCH --error=logs/slurm-synth-%j.err
#SBATCH --partition=a3megatpa

set -euo pipefail

# =============================================================================
# Configuration
# =============================================================================
CONFIG="${1:-configs/synthesis/math_qa_jaen_vllm.yaml}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3-8B}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-1}"
PREVIEW_MODE="${PREVIEW_MODE:-false}"

# =============================================================================
# Setup
# =============================================================================
source .venv/bin/activate

export PYTHONUNBUFFERED=1

echo "=== Environment ==="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Python: $(which python)"
echo "Config: $CONFIG"
echo "vLLM Model: $VLLM_MODEL"
echo "vLLM Port: $VLLM_PORT"
echo ""

nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "nvidia-smi not available"
echo ""

# =============================================================================
# Start vLLM Server
# =============================================================================
echo "=== Starting vLLM Server ==="
echo "Model: $VLLM_MODEL"
echo "Port: $VLLM_PORT"
echo "Tensor Parallel Size: $VLLM_TP_SIZE"
echo ""

python -m vllm.entrypoints.openai.api_server \
    --model "$VLLM_MODEL" \
    --host 0.0.0.0 \
    --port "$VLLM_PORT" \
    --tensor-parallel-size "$VLLM_TP_SIZE" \
    --trust-remote-code \
    &

VLLM_PID=$!
echo "vLLM server PID: $VLLM_PID"

# Wait for vLLM to be ready
echo "Waiting for vLLM server to be ready..."
MAX_RETRIES=60
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; then
        echo "vLLM server is ready!"
        break
    fi
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "  Waiting... ($RETRY_COUNT/$MAX_RETRIES)"
    sleep 5
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo "ERROR: vLLM server failed to start within timeout"
    kill $VLLM_PID 2>/dev/null || true
    exit 1
fi

echo ""

# =============================================================================
# Run Synthesis
# =============================================================================
echo "=== Starting Data Synthesis ==="

SYNTH_ARGS="--config $CONFIG"
if [ "$PREVIEW_MODE" = "true" ]; then
    SYNTH_ARGS="$SYNTH_ARGS --preview"
fi

python synthesizer.py $SYNTH_ARGS

SYNTH_EXIT_CODE=$?

# =============================================================================
# Cleanup
# =============================================================================
echo ""
echo "=== Cleanup ==="
echo "Stopping vLLM server..."
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
echo "Done."

exit $SYNTH_EXIT_CODE
