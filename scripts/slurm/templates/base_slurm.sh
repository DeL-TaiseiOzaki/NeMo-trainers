#!/bin/bash
# Base Slurm environment setup template
# Source this file in Slurm job scripts

# Exit on error
set -euo pipefail

# Print node info
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "GPUs per node: ${SLURM_GPUS_PER_NODE:-N/A}"
echo "Tasks per node: ${SLURM_NTASKS_PER_NODE:-1}"
echo "=========================================="

# Set up environment variables for distributed training
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=${MASTER_PORT:-29500}
export WORLD_SIZE=${SLURM_NTASKS:-1}
export RANK=${SLURM_PROCID:-0}
export LOCAL_RANK=${SLURM_LOCALID:-0}

# NCCL settings
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}

# CUDA settings
export CUDA_DEVICE_MAX_CONNECTIONS=1

echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "WORLD_SIZE: ${WORLD_SIZE}"
echo "=========================================="
