# NeMo Trainers

NVIDIA NeMo Framework ツールをサブモジュールとして統合した LLM トレーニングフレームワーク。
**単一コマンド** `uv run trainer.py --config <config>` で全ての学習アルゴリズムを実行できます。

## Features

| 機能 | 説明 | バックエンド |
|------|------|-------------|
| **GRPO** | Group Relative Policy Optimization による強化学習 | DTensor / Megatron |
| **DPO** | Direct Preference Optimization による選好学習 | DTensor / Megatron |
| **SFT** | Supervised Fine-Tuning（LoRA対応） | DTensor / Megatron |
| **Pretrain** | 継続事前学習 | DTensor / Megatron |

**バックエンド選択**: 全アルゴリズムで `backend: dtensor` または `backend: megatron` を設定可能

## Architecture

```
nemo-trainers/
├── trainer.py            # Unified entry point
├── nemo-trainers/        # Algorithm wrappers (Python package)
├── submodules/           # Git submodules
│   ├── nemo-rl/          # NeMo RL (GRPO/DPO/SFT)
│   ├── nemo-automodel/   # NeMo AutoModel (Pretrain/DTensor)
│   └── megatron-bridge/  # Megatron-Bridge (Pretrain/Megatron)
├── configs/              # Training configurations
├── docs/                 # Documentation
├── data/                 # Data preparation & storage
└── outputs/              # Checkpoints & logs
```

## Requirements

- Python >= 3.10
- CUDA 12.x
- NVIDIA GPU (A100/H100 推奨)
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

## Quick Start

### 1. データ準備（必須）

学習前に必ずデータをローカルにダウンロードしてJSON形式で保存します：

```bash
# OpenMathInstruct-2 (GRPO用)
./scripts/prepare_data.sh nvidia/OpenMathInstruct-2

# SQuAD (SFT用)
./scripts/prepare_data.sh squad

# HelpSteer3 (DPO用)
./scripts/prepare_data.sh nvidia/HelpSteer3

# オプション: サンプル数制限
./scripts/prepare_data.sh nvidia/OpenMathInstruct-2 --max-samples 10000

# オプション: 特定のsplit
./scripts/prepare_data.sh gsm8k --subset main --split test
```

データは `data/datasets/<name>/train.jsonl` に保存されます。

### 2. 学習実行

全てのアルゴリズムを **同一コマンド** で実行できます：

```bash
uv run trainer.py --config <config_path>
```

#### GRPO Training (Math Reasoning)

```bash
uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml
```

#### DPO Training (Preference Learning)

```bash
uv run trainer.py --config configs/dpo_llama3_8b_helpsteer.yaml
```

#### SFT (Supervised Fine-Tuning)

```bash
uv run trainer.py --config configs/sft_llama3_8b.yaml
```

#### Pretrain (Continued Pre-training)

```bash
# DTensor backend (NeMo AutoModel / FSDP2)
uv run trainer.py --config configs/pretrain_llama3_8b_dtensor.yaml

# Megatron backend (Megatron-Bridge)
uv run trainer.py --config configs/pretrain_llama3_8b_megatron.yaml
```

### CLI Overrides

設定値はコマンドラインから上書き可能：

```bash
uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml \
    cluster.gpus_per_node=4 \
    grpo.max_num_steps=50000 \
    policy.train_global_batch_size=32
```

### Evaluation

```bash
./scripts/eval.sh configs/eval_math.yaml
```

## Configuration Format

設定ファイルは NeMo RL 形式の YAML を使用。`algorithm` と `backend` フィールドで学習方式を指定：

```yaml
# configs/grpo_qwen2.5_1.5b_math.yaml

# アルゴリズム識別子（必須）
algorithm: grpo  # sft, grpo, dpo, pretrain のいずれか

# バックエンド（全アルゴリズム共通）
backend: dtensor  # dtensor (FSDP2) または megatron (Megatron-Core)

grpo:
  num_prompts_per_step: 32
  num_generations_per_prompt: 16
  max_num_steps: 100000

policy:
  model_name: Qwen/Qwen2.5-1.5B
  precision: bfloat16
  train_global_batch_size: 64

# データは必ずローカルJSONLファイルを指定
data:
  dataset_path: "data/datasets/openmathinstruct2/train.jsonl"
  val_dataset_path: "data/datasets/openmathinstruct2/validation.jsonl"
  prompt_file: "prompts/system/math_cot.txt"

cluster:
  num_nodes: 1
  gpus_per_node: 8

checkpointing:
  checkpoint_dir: outputs/checkpoints/grpo

logger:
  wandb_enabled: true
```

## Project Structure

```
nemo-trainers/
├── trainer.py                  # Unified entry point
├── nemo-trainers/              # Algorithm wrappers (Python package)
│   ├── __init__.py
│   ├── sft.py                  # SFT trainer
│   ├── grpo.py                 # GRPO trainer
│   ├── dpo.py                  # DPO trainer
│   ├── pretrain.py             # Pretrain trainer (DTensor/Megatron)
│   └── utils.py                # Shared utilities (backend config)
│
├── submodules/                 # Git submodules
│   ├── nemo-rl/                # NVIDIA-NeMo/RL
│   ├── nemo-automodel/         # NVIDIA-NeMo/Automodel
│   └── megatron-bridge/        # NVIDIA-NeMo/Megatron-Bridge
│
├── configs/                    # Training configurations
├── docs/                       # Documentation
├── scripts/                    # Utility scripts
├── data/                       # Datasets
└── outputs/                    # Checkpoints & logs
```

## Supported Models

| Model | Parameters | Example Config |
|-------|------------|----------------|
| Meta-Llama-3-8B | 8B | `sft_llama3_8b.yaml`, `dpo_llama3_8b_helpsteer.yaml`, `pretrain_llama3_8b_*.yaml` |
| Qwen2.5-1.5B | 1.5B | `grpo_qwen2.5_1.5b_math.yaml` |

## Available Configs

| Config | Algorithm | Description |
|--------|-----------|-------------|
| `grpo_qwen2.5_1.5b_math.yaml` | GRPO | Math reasoning with OpenMathInstruct-2 |
| `sft_llama3_8b.yaml` | SFT | Supervised fine-tuning with SQuAD |
| `dpo_llama3_8b_helpsteer.yaml` | DPO | Preference learning with HelpSteer3 |
| `pretrain_llama3_8b_dtensor.yaml` | Pretrain | Continued pre-training (DTensor/FSDP2) |
| `pretrain_llama3_8b_megatron.yaml` | Pretrain | Continued pre-training (Megatron-Core) |

## Submodule Management

```bash
# Update all submodules to latest
git submodule update --remote

# Update specific submodule
git submodule update --remote submodules/nemo-rl
git submodule update --remote submodules/nemo-automodel
git submodule update --remote submodules/megatron-bridge

# Check submodule status
git submodule status
```

## Development

```bash
# Install dev dependencies
uv sync --all-extras

# Lint
ruff check .
ruff format .
```

## Documentation

### Project Docs

- [docs/quickstart.md](docs/quickstart.md) - Quick start guide
- [docs/architecture.md](docs/architecture.md) - System architecture
- [docs/configuration.md](docs/configuration.md) - Configuration reference
- [docs/algorithms.md](docs/algorithms.md) - Training algorithms
- [docs/backends.md](docs/backends.md) - DTensor vs Megatron backends

### External References

- [NeMo RL](https://github.com/NVIDIA-NeMo/RL) - Post-training (GRPO/DPO/SFT)
- [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) - Pre-training (DTensor/FSDP2)
- [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) - Pre-training (Megatron-Core)

## License

Apache 2.0
