# NeMo-Trainers Design Document

> This document tracks design decisions made during conversations.
> Updated: 2025-12-31

## Overview

NeMo-Trainers is a wrapper project for NVIDIA NeMo Framework tools, providing a unified interface for LLM post-training workflows including data preparation, training, and evaluation.

**Goal**: Enable end-to-end LLM training using NeMo Framework components with minimal configuration overhead.

## Architecture

### NeMo Framework Tool Ecosystem

```
┌─────────────────────────────────────────────────────────────────┐
│                    NeMo Framework Ecosystem                      │
├─────────────────┬─────────────────────┬─────────────────────────┤
│   Data Prep     │     Training        │     Evaluation          │
├─────────────────┼─────────────────────┼─────────────────────────┤
│ NeMo Curator    │ NeMo RL             │ NeMo Evaluator          │
│ (Dedup/Filter)  │ (GRPO/DPO/SFT/RM)   │ (100+ benchmarks)       │
│                 │                     │                         │
│ DataDesigner    │ NeMo AutoModel      │                         │
│ (Synthetic SDG) │ (Pretrain/SFT/PEFT) │                         │
│                 │                     │                         │
│                 │ Megatron-Bridge     │                         │
│                 │ (Checkpoint conv)   │                         │
│                 │                     │                         │
│                 │ NeMo Gym            │                         │
│                 │ (RL Environments)   │                         │
└─────────────────┴─────────────────────┴─────────────────────────┘
```

### Key Insight: NeMo RL is NOT a pip library

**Critical Understanding**: NeMo RL is a **standalone repository** with its own execution environment. It cannot be imported as `from nemo_rl import ...`. Instead, scripts are executed directly via `uv run python examples/run_*.py`.

## Current Problems Analysis

### Problem 1: Incorrect NeMo RL Usage

```python
# WRONG - Current implementation
from nemo_rl.algorithms.sft import setup, sft_train

# CORRECT - How NeMo RL works
# Execute from nemo-rl repository:
uv run python examples/run_sft.py --config configs/sft.yaml
```

### Problem 2: Unnecessary Config Translation

Current design creates a custom config format and translates it to NeMo RL format. This is unnecessary - use NeMo RL config format directly.

### Problem 3: Backend Confusion

Current design has separate "backends" (nemo_rl vs megatron). In reality, NeMo RL internally supports both DTensor and Megatron backends, selected via config.

## Implementation Plan

### Recommended Architecture: Git Submodule Approach

```
nemo-trainers/
├── nemo-rl/                     # git submodule: NVIDIA-NeMo/RL
│
├── configs/                     # Flat YAML (NeMo RL format)
│   ├── grpo_qwen2.5_1.5b_math.yaml
│   ├── sft_llama3_8b.yaml
│   └── dpo_llama3_8b_helpsteer.yaml
│
├── scripts/
│   ├── train.sh                 # Universal launcher
│   └── eval.sh
│
├── environments/                # Custom NeMo Gym environments
├── data/                        # Datasets
└── outputs/                     # Results
```

### Patterns & Approaches

| Pattern | Purpose | Notes |
|---------|---------|-------|
| Git Submodule | Include NeMo RL repo | Keep in sync with upstream |
| Flat YAML Config | NeMo RL compatibility | No translation layer |
| Wrapper Scripts | Unified interface | Handle cd and uv run |
| CLI Overrides | Runtime customization | `key.subkey=value` format |

### Libraries & Roles

| Library | Role | Execution | Notes |
|---------|------|-----------|-------|
| NeMo RL | RL Training (GRPO/DPO/SFT) | `uv run` in submodule | Main training engine |
| NeMo AutoModel | DTensor training backend | Used by NeMo RL | Internal to NeMo RL |
| Megatron-Bridge | Megatron backend + conversion | Used by NeMo RL | Internal to NeMo RL |
| NeMo Evaluator | Model benchmarking | `nemo-evaluator-launcher` | Separate pip install |
| NeMo Curator | Data curation | Python library | For data prep |
| NeMo Gym | RL environments | `ng_run`, `ng_collect_rollouts` | For custom envs |

### Key Decisions

| Decision | Rationale | Alternatives Considered | Date |
|----------|-----------|------------------------|------|
| Use git submodule for NeMo RL | NeMo RL is not pip-installable | Fork, copy files | 2025-12-31 |
| Use NeMo RL config format directly | Avoid translation bugs | Custom format | 2025-12-31 |
| Wrapper scripts instead of Python | Simple, transparent | Python CLI | 2025-12-31 |

## Config Format (NeMo RL Compatible)

```yaml
# configs/grpo_qwen2.5_1.5b_math.yaml
policy:
  model_name: Qwen/Qwen2.5-1.5B
  precision: bfloat16
  train_global_batch_size: 64
  dtensor_cfg:
    enabled: true
    tensor_parallel_size: 1

grpo:
  num_prompts_per_step: 32
  num_generations_per_prompt: 16
  max_steps: 100000

data:
  dataset_name: nvidia/OpenMathInstruct-2

cluster:
  num_nodes: 1
  gpus_per_node: 8

checkpointing:
  checkpoint_dir: outputs/checkpoints/grpo

logger:
  wandb_enabled: true
```

## Usage Examples

```bash
# Setup (one-time)
git submodule update --init --recursive

# GRPO Training
./scripts/train.sh grpo configs/grpo_qwen2.5_1.5b_math.yaml

# With overrides
./scripts/train.sh grpo configs/grpo_qwen2.5_1.5b_math.yaml \
    cluster.gpus_per_node=4 \
    grpo.max_steps=50000

# SFT Training
./scripts/train.sh sft configs/sft_llama3_8b.yaml

# Evaluation
./scripts/eval.sh configs/eval_math.yaml
```

## TODO

- [ ] Add NeMo RL as git submodule
- [ ] Migrate configs to NeMo RL format
- [ ] Create wrapper scripts
- [ ] Remove current src/nemo_trainers implementation
- [ ] Update README
- [ ] Test end-to-end workflow

## Open Questions

- [ ] Should we include NeMo Evaluator as submodule or pip install?
- [ ] How to handle NeMo Gym custom environments?
- [ ] Multi-node SLURM integration approach?

## Changelog

| Date | Changes |
|------|---------|
| 2025-12-31 | Complete architecture redesign based on NeMo Framework analysis |
| | Initial |
