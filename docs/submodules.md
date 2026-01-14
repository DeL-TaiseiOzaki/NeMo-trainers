# Submodules Reference

NeMo-trainers が統合する 7 つのサブモジュールの詳細リファレンス。

## Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        NeMo-trainers Ecosystem                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  [Data Pipeline]                                                        │
│  nemo-curator ──────→ nemo-datadesigner                                │
│  (洗浄/重複排除/品質)    (合成データ生成)                                 │
│                                                                         │
│  [Training Pipeline]                                                    │
│  nemo-automodel ←───→ megatron-bridge                                  │
│  (DTensor/FSDP2)        (Megatron-Core)                                │
│                                                                         │
│  [Alignment Pipeline]                                                   │
│  nemo-gym ──────────→ nemo-rl                                          │
│  (RL環境/報酬)          (GRPO/DPO/SFT/蒸留)                             │
│                                                                         │
│  [Evaluation Pipeline]                                                  │
│  nemo-evaluator                                                         │
│  (18ハーネス/100+ベンチマーク)                                           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 1. nemo-rl (Post-Training)

**目的**: LLM の事後学習（アライメント）のための強化学習ライブラリ

### 対応アルゴリズム

| Algorithm | Description | Use Case |
|-----------|-------------|----------|
| **GRPO** | Group Relative Policy Optimization | 数学推論、コード生成 |
| **DPO** | Direct Preference Optimization | 選好学習 |
| **SFT** | Supervised Fine-Tuning | 教師ありファインチューニング |
| **DAPO** | Decoupled Clip + Dynamic Sampling | 安定した強化学習 |
| **Distillation** | On-policy Distillation | 大→小モデル蒸留 |
| **RM** | Reward Model Training | 報酬モデル学習 |

### バックエンド

| Backend | Library | Parallelism | Use Case |
|---------|---------|-------------|----------|
| **DTensor** | PyTorch native | FSDP2, TP, SP, CP | 開発・小規模 |
| **Megatron** | Megatron-Core | TP, PP, SP, EP, CP | 大規模分散 |
| **vLLM** | vLLM | - | 高速推論 |

### 主要 Config

```yaml
# Policy (モデル・学習設定)
policy:
  model_name: str              # HuggingFace model ID
  train_global_batch_size: int
  train_micro_batch_size: int
  precision: "bfloat16" | "float32"
  max_total_sequence_length: int
  dtensor_cfg:                 # DTensor バックエンド
    enabled: bool
    tensor_parallel_size: int
  megatron_cfg:                # Megatron バックエンド
    enabled: bool
  generation:                  # 推論設定
    backend: "vllm" | "megatron"
    vllm_cfg: {...}

# Algorithm-specific
grpo:
  num_prompts_per_step: int
  num_generations_per_prompt: int
  max_num_steps: int
  normalize_rewards: bool
  use_leave_one_out_baseline: bool

sft:
  max_num_steps: int
  max_num_epochs: int
  val_period: int

dpo:
  reference_policy_kl_penalty: float
  preference_loss_weight: float
  sft_loss_weight: float

# Loss function
loss_fn:
  reference_policy_kl_penalty: float
  ratio_clip_min: float
  ratio_clip_max: float
  token_level_loss: bool
```

### エントリーポイント

```python
from nemo_rl.algorithms.grpo import grpo_train, setup as grpo_setup
from nemo_rl.algorithms.sft import sft_train, setup as sft_setup
from nemo_rl.algorithms.dpo import dpo_train, setup as dpo_setup
```

---

## 2. nemo-automodel (DTensor Training)

**目的**: PyTorch DTensor ネイティブの SPMD 学習ライブラリ

### 機能

- **Parallelism**: FSDP2, Tensor Parallel, Context Parallel, Sequence Parallel
- **Training**: Pretraining, SFT, LoRA/PEFT
- **Models**: LLM (Llama, Qwen, Mistral, etc.) + VLM (Qwen-VL, Gemma3-VL)
- **Features**: Sequence packing, FP8, Distributed Checkpointing

### CLI

```bash
automodel train --config config.yaml
automodel convert --source hf --target dtensor
```

### 主要 Config

```yaml
model:
  name: str
  precision: str
training:
  global_batch_size: int
  micro_batch_size: int
  max_steps: int
parallelism:
  tensor_parallel: int
  fsdp: bool
  sequence_parallel: bool
```

---

## 3. megatron-bridge (Megatron Training)

**目的**: HuggingFace ↔ Megatron-Core 間のブリッジ層

### 機能

- **Conversion**: HF ↔ Megatron チェックポイント双方向変換
- **Training**: Pretraining, SFT, LoRA
- **Models**: 40+ モデル対応 (Llama, Qwen, Mistral, DeepSeek, etc.)
- **Parallelism**: TP, PP, DP, EP, CP (6D parallelism)
- **Precision**: FP8, BF16, FP4

### API

```python
from megatron.bridge import AutoBridge
from megatron.bridge.training import pretrain, finetune
```

### 主要 Config

```yaml
model:
  name: str
  tensor_parallel_size: int
  pipeline_parallel_size: int
training:
  global_batch_size: int
  fp8: bool
```

---

## 4. nemo-curator (Data Curation)

**目的**: GPU 加速データキュレーションパイプライン

### 対応モダリティ

| Modality | Capabilities |
|----------|-------------|
| **Text** | 重複排除 (exact/fuzzy/semantic), 品質フィルタ (30+ heuristics), 言語検出 |
| **Image** | CLIP embedding, Aesthetic filter, NSFW detection |
| **Video** | Scene detection, Frame extraction, Motion filter |
| **Audio** | ASR transcription, WER filter, Duration analysis |

### 技術

- **GPU Acceleration**: RAPIDS (cuDF, cuML, cuGraph)
- **Distribution**: Ray
- **Performance**: 16x faster fuzzy dedup, 40% TCO reduction

### API

```python
from nemo_curator import DocumentDataset
from nemo_curator.filters import QualityFilter
from nemo_curator.dedup import FuzzyDuplicates
```

---

## 5. nemo-datadesigner (Synthetic Data)

**目的**: LLM による合成データ生成フレームワーク

### カラムタイプ

| Type | Description |
|------|-------------|
| **Sampler** | UUID, DateTime, Category, Person, Gaussian, Uniform |
| **LLM Text** | Jinja2 template + LLM generation |
| **LLM Code** | Code generation with validation |
| **Expression** | Derived columns from existing data |
| **Validation** | Python, SQL, Code, Remote validators |
| **Seed** | Seed dataset-based generation |

### API

```python
from data_designer import DataDesigner, DataDesignerConfigBuilder
designer = DataDesigner(config)
dataset = designer.generate(num_samples=1000)
```

---

## 6. nemo-gym (RL Environments)

**目的**: LLM RL 学習用環境フレームワーク

### Resource Servers

| Category | Environments |
|----------|-------------|
| **Agent** | Calendar, Google Search, Math, Workplace Assistant |
| **Coding** | Code Gen, Mini SWE Agent |
| **Knowledge** | MCQA, Equivalence Judge |
| **Math** | Math with Judge, Stack Overflow |
| **Instruction** | Structured Outputs |

### 機能

- **Scaffolding**: Multi-step, multi-turn, user modeling
- **Rollout**: Ray-based distributed rollout collection
- **Interoperability**: NeMo RL, VeRL compatible

### CLI

```bash
ng_run --config env_config.yaml
ng_collect_rollouts --config rollout_config.yaml
```

---

## 7. nemo-evaluator (Evaluation)

**目的**: 100+ ベンチマーク対応の評価プラットフォーム

### Evaluation Harnesses (18種)

| Harness | Benchmarks |
|---------|------------|
| **BFCL** | Function calling |
| **BigCode** | Code generation (HumanEval, MBPP) |
| **GARAK** | Safety evaluation |
| **HELM** | Comprehensive LM evaluation |
| **MMLU** | Multi-task language understanding |
| **MT-Bench** | Multi-turn conversation |
| **VLMEvalKit** | Vision-Language models |
| ... | 100+ total benchmarks |

### 機能

- **Deployment**: Local, SLURM, Lepton AI, Cloud
- **Reproducibility**: Seed capture, config tracking
- **Extensibility**: Custom harnesses, private datasets

### CLI

```bash
nemo-evaluator-launcher --config eval_config.yaml
```

---

## Submodule Management

```bash
# Initialize all submodules
git submodule update --init --recursive

# Update all to latest
git submodule update --remote

# Update specific submodule
git submodule update --remote submodules/nemo-rl

# Check status
git submodule status
```

## Wrapper Integration Pattern

NeMo-trainers は各サブモジュールを以下のパターンでラップ：

```python
# nemo-trainers/grpo.py (example)
def run_grpo(config: dict) -> None:
    """GRPO training wrapper."""
    # 1. Configure backend
    config = configure_backend(config)

    # 2. Setup tokenizer & data
    tokenizer = get_tokenizer(config["policy"]["tokenizer"])
    dataset = load_dataset(config["data"])

    # 3. Call nemo-rl algorithm
    from nemo_rl.algorithms.grpo import grpo_train, setup
    policy, generation, clusters, ... = setup(config, tokenizer, dataset)
    grpo_train(config, policy, generation, clusters, ...)
```
