# Architecture

## Overview

NeMo Trainers は NVIDIA NeMo Framework ツールを Git サブモジュールとして統合した統一フレームワーク。
データ加工から学習、評価まで LLM 開発の全工程をカバー。

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        NeMo-trainers Framework                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌───────────────────────────────────────────────────────────────────┐ │
│  │                         trainer.py (CLI)                          │ │
│  │                 uv run trainer.py --config <yaml>                 │ │
│  └───────────────────────────────────────────────────────────────────┘ │
│                                    │                                    │
│                                    v                                    │
│  ┌───────────────────────────────────────────────────────────────────┐ │
│  │                   nemo-trainers/ (Wrappers)                       │ │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌──────────┐ ┌───────────┐  │ │
│  │  │ sft.py  │ │ grpo.py │ │ dpo.py  │ │pretrain.py│ │ curator.py│  │ │
│  │  └────┬────┘ └────┬────┘ └────┬────┘ └─────┬─────┘ └─────┬─────┘  │ │
│  └───────┼───────────┼───────────┼────────────┼─────────────┼────────┘ │
│          │           │           │            │             │          │
│          v           v           v            v             v          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                      submodules/ (7 tools)                      │   │
│  │                                                                 │   │
│  │  [Data]          [Training]           [Alignment]    [Eval]    │   │
│  │  ┌──────────┐   ┌────────────────┐   ┌──────────┐   ┌───────┐  │   │
│  │  │ curator  │   │  nemo-automodel │   │ nemo-rl  │   │evaluator│  │   │
│  │  │datadesign│   │ megatron-bridge │   │ nemo-gym │   │       │  │   │
│  │  └──────────┘   └────────────────┘   └──────────┘   └───────┘  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Components

### Entry Point

| File | Purpose | Command |
|------|---------|---------|
| `trainer.py` | Unified CLI | `uv run trainer.py --config <yaml>` |

### Algorithm Wrappers (nemo-trainers/)

| Module | Algorithm | Backend | Source |
|--------|-----------|---------|--------|
| `sft.py` | Supervised Fine-Tuning | DTensor/Megatron | nemo-rl |
| `grpo.py` | GRPO (RL) | DTensor/Megatron + vLLM | nemo-rl |
| `dpo.py` | DPO (Preference) | DTensor/Megatron | nemo-rl |
| `pretrain.py` | Pre-training | DTensor/Megatron | nemo-automodel/megatron-bridge |
| `utils.py` | Backend configuration | - | - |

### Submodules (7 tools)

| Category | Submodule | Purpose |
|----------|-----------|---------|
| **Data** | `nemo-curator` | Data cleaning, dedup, filtering |
| **Data** | `nemo-datadesigner` | Synthetic data generation |
| **Training** | `nemo-automodel` | DTensor/FSDP2 training |
| **Training** | `megatron-bridge` | Megatron-Core training |
| **Alignment** | `nemo-rl` | GRPO/DPO/SFT/Distillation |
| **Alignment** | `nemo-gym` | RL environments |
| **Evaluation** | `nemo-evaluator` | 100+ benchmarks |

## Data Flow

### Training Flow

```
┌─────────────┐     ┌───────────────┐     ┌─────────────────┐
│   Config    │ --> │   trainer.py  │ --> │  nemo-trainers/ │
│  (YAML)     │     │  (Dispatcher) │     │  (Wrapper)      │
└─────────────┘     └───────────────┘     └─────────────────┘
                                                   │
                          ┌────────────────────────┼────────────────────────┐
                          │                        │                        │
                          v                        v                        v
                    ┌──────────┐            ┌──────────────┐         ┌──────────────┐
                    │ nemo-rl  │            │nemo-automodel│         │megatron-bridge│
                    │GRPO/DPO/ │            │  (DTensor)   │         │  (Megatron)  │
                    │SFT       │            └──────────────┘         └──────────────┘
                    └──────────┘
                          │
                          v
                    ┌──────────┐
                    │ nemo-gym │
                    │(RL Env)  │
                    └──────────┘
```

### Full Pipeline Flow

```
[Raw Data]
     │
     v
┌──────────────┐
│ nemo-curator │  Data cleaning, dedup, quality filtering
└──────────────┘
     │
     v
┌────────────────┐
│nemo-datadesigner│  Synthetic data generation (optional)
└────────────────┘
     │
     v
[Prepared Dataset]
     │
     ├─────────────────────────────────┐
     v                                 v
┌──────────────┐                ┌──────────────┐
│nemo-automodel│                │megatron-bridge│
│ Pre-training │                │ Pre-training │
└──────────────┘                └──────────────┘
     │                                 │
     └────────────┬────────────────────┘
                  v
           [Base Model]
                  │
                  v
            ┌──────────┐
            │ nemo-rl  │  Post-training (SFT → GRPO/DPO)
            │+ nemo-gym│
            └──────────┘
                  │
                  v
           [Aligned Model]
                  │
                  v
          ┌──────────────┐
          │nemo-evaluator│  Benchmark evaluation
          └──────────────┘
```

## Directory Structure

```
nemo-trainers/
├── trainer.py              # Unified entry point
├── nemo-trainers/          # Algorithm wrappers (Python package)
│   ├── __init__.py
│   ├── sft.py              # SFT wrapper
│   ├── grpo.py             # GRPO wrapper
│   ├── dpo.py              # DPO wrapper
│   ├── pretrain.py         # Pretrain wrapper (DTensor/Megatron)
│   └── utils.py            # Backend configuration
│
├── submodules/             # Git submodules (7 tools)
│   ├── nemo-rl/            # RL post-training
│   ├── nemo-automodel/     # DTensor training
│   ├── megatron-bridge/    # Megatron training
│   ├── nemo-curator/       # Data curation
│   ├── nemo-datadesigner/  # Synthetic data
│   ├── nemo-gym/           # RL environments
│   └── nemo-evaluator/     # Evaluation
│
├── configs/                # Training configurations
│   ├── grpo_*.yaml
│   ├── sft_*.yaml
│   ├── dpo_*.yaml
│   └── pretrain_*.yaml
│
├── data/                   # Data preparation
│   ├── prepare.py          # Dataset downloader
│   ├── datasets/           # Downloaded datasets (gitignored)
│   └── processors/         # Data processors
│
├── environments/           # Custom RL environments
│   └── math/               # Math verification
│
├── scripts/                # Utility scripts
│   ├── prepare_data.sh     # Data preparation
│   ├── train.sh            # Training launcher
│   └── eval.sh             # Evaluation
│
├── docs/                   # Documentation
└── outputs/                # Checkpoints and logs
```

## Backend Selection

NeMo-trainers は `backend:` フィールドで学習バックエンドを選択：

```yaml
backend: dtensor   # PyTorch DTensor (FSDP2) - 開発向け
backend: megatron  # Megatron-Core - 大規模分散向け
```

### Backend Routing

```python
# trainer.py (simplified)
def main(config_path: str, overrides: list[str]):
    config = load_config(config_path, overrides)
    algorithm = config.get("algorithm")
    backend = config.get("backend", "dtensor")

    # Configure backend in policy section
    config = configure_backend(config, backend)

    # Route to appropriate wrapper
    if algorithm == "grpo":
        from nemo_trainers.grpo import run_grpo
        run_grpo(config)
    elif algorithm == "sft":
        from nemo_trainers.sft import run_sft
        run_sft(config)
    # ...
```

### Comparison

| Aspect | DTensor | Megatron |
|--------|---------|----------|
| **Library** | PyTorch native | Megatron-Core |
| **Parallelism** | FSDP2, TP, SP, CP | TP, PP, SP, EP, CP |
| **Setup** | Simpler | More complex |
| **Scale** | 1-8 GPUs typical | 8-1000s GPUs |
| **HF Compat** | Native | Requires conversion |
| **Precision** | BF16, FP32 | FP8, BF16, FP4 |
