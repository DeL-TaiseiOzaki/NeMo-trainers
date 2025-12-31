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

# Install dependencies
uv sync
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
