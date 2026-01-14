#!/bin/bash
#SBATCH --job-name=train
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=200
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#SBATCH --partition=a3megatpa
#SBATCH --nodelist=megatpa-a3meganodeset-1

set -euo pipefail

source .venv/bin/activate

CONFIG="${1:-configs/sft_baseline9b_stackmath.yaml}"

# Disable Python output buffering for real-time logging
export PYTHONUNBUFFERED=1

# Debug: Show environment
echo "=== Environment ==="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "CUDA_HOME: ${CUDA_HOME:-not set}"
echo "Python: $(which python)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "nvidia-smi not available"
echo ""
echo "=== Starting training ==="
echo "Config: $CONFIG"
echo ""

python trainer.py --config "$CONFIG"
