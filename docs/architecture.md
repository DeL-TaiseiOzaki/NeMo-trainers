# Architecture

## Overview

NeMo Trainers is a unified training framework that integrates NVIDIA NeMo Framework tools as git submodules.

```
┌─────────────────────────────────────────────────────────────────┐
│                       NeMo Trainers                              │
├──────────────────────────────────────────────────────────────────┤
│  trainer.py                                                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    nemo-trainers/                         │   │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────────┐ │   │
│  │  │  sft.py │ │ grpo.py │ │ dpo.py  │ │   pretrain.py   │ │   │
│  │  └────┬────┘ └────┬────┘ └────┬────┘ └────────┬────────┘ │   │
│  └───────┼───────────┼───────────┼───────────────┼──────────┘   │
│          │           │           │               │               │
│          v           v           v               v               │
│  ┌───────────────────────────────────┐  ┌────────────────────┐  │
│  │           nemo-rl/                │  │   nemo-automodel/  │  │
│  │    (Post-training: GRPO/DPO/SFT)  │  │  (DTensor Pretrain)│  │
│  └───────────────────────────────────┘  └────────────────────┘  │
│                                         ┌────────────────────┐  │
│                                         │  megatron-bridge/  │  │
│                                         │(Megatron Pretrain) │  │
│                                         └────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### Entry Point

| File | Purpose |
|------|---------|
| `trainer.py` | Unified CLI entry point |

### Algorithm Wrappers

| Module | Algorithm | Backend |
|--------|-----------|---------|
| `nemo-trainers/sft.py` | Supervised Fine-Tuning | NeMo RL |
| `nemo-trainers/grpo.py` | Group Relative Policy Optimization | NeMo RL |
| `nemo-trainers/dpo.py` | Direct Preference Optimization | NeMo RL |
| `nemo-trainers/pretrain.py` | Continued Pre-training | AutoModel / Megatron-Bridge |

### Git Submodules

| Submodule | Purpose | Source |
|-----------|---------|--------|
| `submodules/nemo-rl/` | RL Post-training | NVIDIA-NeMo/RL |
| `submodules/nemo-automodel/` | DTensor Training | NVIDIA-NeMo/Automodel |
| `submodules/megatron-bridge/` | Megatron Training + Conversion | NVIDIA-NeMo/Megatron-Bridge |

## Data Flow

```
┌─────────────┐     ┌───────────────┐     ┌─────────────────┐
│   Config    │ --> │   trainer.py  │ --> │  Algorithm      │
│  (YAML)     │     │  (Dispatcher) │     │  Wrapper        │
└─────────────┘     └───────────────┘     └─────────────────┘
                                                   │
                                                   v
                                          ┌─────────────────┐
                                          │   Submodule     │
                                          │  (nemo-rl, etc) │
                                          └─────────────────┘
                                                   │
                                                   v
                                          ┌─────────────────┐
                                          │   Checkpoint    │
                                          │  (outputs/)     │
                                          └─────────────────┘
```

## Directory Structure

```
nemo-trainers/
├── trainer.py              # Unified entry point
├── nemo-trainers/          # Algorithm wrappers (Python package)
│   ├── __init__.py
│   ├── sft.py
│   ├── grpo.py
│   ├── dpo.py
│   ├── pretrain.py
│   └── utils.py
│
├── submodules/             # Git submodules
│   ├── nemo-rl/            # NeMo RL
│   ├── nemo-automodel/     # NeMo AutoModel
│   └── megatron-bridge/    # Megatron-Bridge
│
├── configs/                # Training configurations
├── scripts/                # Utility scripts
├── data/                   # Data preparation
├── docs/                   # Documentation
└── outputs/                # Checkpoints and logs
```
