# Quick Start

## Prerequisites

- Python >= 3.10
- CUDA 12.x
- NVIDIA GPU (A100/H100 recommended)
- uv (Python package manager)

## Installation

```bash
# Clone repository with submodules
git clone --recursive <repo-url> nemo-trainers
cd nemo-trainers

# Or if already cloned:
git submodule update --init --recursive

# Create virtual environment
uv venv

# Activate environment (sets CUDA/cuDNN paths)
source .venv/bin/activate

# Install dependencies
uv sync --all-extras
```

## Environment Setup (CUDA/cuDNN)

The `.venv/bin/activate` script automatically configures CUDA environment variables required for building NeMo components (TransformerEngine, Megatron-Core, etc.).

### Required Environment Variables

| Variable | Description | Default Path |
|----------|-------------|--------------|
| `CUDA_HOME` | CUDA Toolkit root | `/usr/local/cuda-12.8` |
| `CUDNN_PATH` | cuDNN installation root | `/usr` |
| `CUDNN_INCLUDE_DIR` | cuDNN headers | `/usr/include/x86_64-linux-gnu` |
| `CUDNN_LIBRARY` | cuDNN libraries | `/usr/lib/x86_64-linux-gnu` |

### Custom Paths

If your system has different paths, edit `.venv/bin/activate`:

```bash
# Example: Custom CUDA path
export CUDA_HOME="/opt/cuda-12.4"
export CUDNN_PATH="/opt/cudnn"
export CUDNN_INCLUDE_DIR="/opt/cudnn/include"
export CUDNN_LIBRARY="/opt/cudnn/lib"
```

### Slurm Job Scripts

For batch jobs, source the activate script before running:

```bash
#!/bin/bash
#SBATCH --job-name=nemo-train
#SBATCH --gpus=8

source /path/to/nemo-trainers/.venv/bin/activate
uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml
```

## Basic Usage

All training algorithms use a single command:

```bash
uv run trainer.py --config <config_path>
```

## Training Examples

### SFT (Supervised Fine-Tuning)

```bash
uv run trainer.py --config configs/sft_llama3_8b.yaml
```

### GRPO (Math Reasoning)

```bash
uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml
```

### DPO (Preference Learning)

```bash
uv run trainer.py --config configs/dpo_llama3_8b_helpsteer.yaml
```

### Pre-training

```bash
# DTensor backend (FSDP2)
uv run trainer.py --config configs/pretrain_llama3_8b_dtensor.yaml

# Megatron backend
uv run trainer.py --config configs/pretrain_llama3_8b_megatron.yaml
```

## CLI Overrides

Override config values from command line:

```bash
uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml \
    cluster.gpus_per_node=4 \
    grpo.max_num_steps=50000 \
    policy.train_global_batch_size=32
```

## Data Preparation

Before training, prepare data locally:

```bash
# OpenMathInstruct-2 (GRPO)
./scripts/prepare_data.sh nvidia/OpenMathInstruct-2

# SQuAD (SFT)
./scripts/prepare_data.sh squad

# HelpSteer3 (DPO)
./scripts/prepare_data.sh nvidia/HelpSteer3
```

## Next Steps

- [Configuration Guide](./configuration.md) - Detailed config options
- [Algorithms](./algorithms.md) - Algorithm-specific settings
- [Backends](./backends.md) - DTensor vs Megatron
