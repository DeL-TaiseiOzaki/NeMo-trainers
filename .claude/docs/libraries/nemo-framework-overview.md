# NeMo Framework Overview

## Summary of Tools

| Tool | Purpose | Usage Pattern | Key Feature |
|------|---------|---------------|-------------|
| **NeMo RL** | RL Post-training (GRPO, DPO, SFT, RM) | `uv run python examples/run_*.py` | Ray-based distributed RL |
| **NeMo AutoModel** | LLM/VLM Training (Pretrain, SFT, PEFT) | `uv run torchrun ... finetune.py` | DTensor-native SPMD |
| **Megatron-Bridge** | HF↔Megatron conversion + Training | `from megatron.bridge import AutoBridge` | Checkpoint bridge |
| **NeMo Evaluator** | Model Benchmarking | `nemo-evaluator-launcher run` | 100+ benchmarks |
| **NeMo Curator** | Data Curation | Python library | GPU-accelerated dedup/filter |
| **DataDesigner** | Synthetic Data Generation | Python library | LLM-based SDG |
| **NeMo Gym** | RL Environments | `ng_run`, `ng_collect_rollouts` | Tool use, math, coding envs |

---

## 1. NeMo RL

**Purpose**: Reinforcement Learning post-training for LLMs

**Algorithms**:
- GRPO/GSPO/DAPO (Group Relative Policy Optimization)
- DPO (Direct Preference Optimization)
- SFT (Supervised Fine-Tuning)
- RM (Reward Modeling)
- On-policy Distillation

**Training Backends**:
- **DTensor**: PyTorch FSDP2, TP, SP, PP, CP (via NeMo AutoModel)
- **Megatron**: Megatron Core parallelisms (via Megatron-Bridge)

**Generation Backends**:
- **vLLM**: High-throughput inference
- **Megatron Inference**: Native Megatron inference

**Usage Pattern**:
```bash
# Clone repository
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
cd nemo-rl
uv venv

# Run GRPO
uv run python examples/run_grpo_math.py --config examples/configs/grpo_math_1B.yaml

# Run SFT
uv run python examples/run_sft.py

# Run DPO
uv run python examples/run_dpo.py

# CLI overrides
uv run python examples/run_grpo_math.py \
  policy.model_name="Qwen/Qwen2.5-1.5B" \
  cluster.gpus_per_node=8
```

**Key Point**: NeMo RL is a **standalone repository**, not a pip-installable library. Execute scripts directly via `uv run`.

---

## 2. NeMo AutoModel

**Purpose**: LLM/VLM training with PyTorch DTensor parallelism

**Features**:
- Day-0 Hugging Face model support
- FSDP2, TP, CP, SP, PP parallelisms
- SFT, PEFT (LoRA), Pretraining
- FP8 training support
- YAML-driven recipes

**Usage Pattern**:
```bash
pip install nemo_automodel

# Single GPU SFT
uv run python examples/llm_finetune/finetune.py \
  -c examples/llm_finetune/llama3_2/llama3_2_1b_squad.yaml

# Multi-GPU with torchrun
uv run torchrun --nproc-per-node=8 \
  examples/llm_finetune/finetune.py \
  -c examples/llm_finetune/llama3_2/llama3_2_1b_squad.yaml

# CLI override
uv run automodel finetune llm \
  --nproc-per-node=8 \
  -c config.yaml \
  --step_scheduler.local_batch_size 16
```

**Relationship with NeMo RL**: NeMo RL uses AutoModel as its DTensor training backend internally.

---

## 3. Megatron-Bridge

**Purpose**: Bridge between Hugging Face and Megatron Core

**Features**:
- Bidirectional checkpoint conversion (HF ↔ Megatron)
- Parallelism-aware conversion (TP/PP/CP/EP)
- Memory-efficient per-parameter streaming
- Training loop based on Megatron Core

**Usage Pattern**:
```python
from megatron.bridge import AutoBridge

# Load HF model and convert to Megatron
bridge = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-1B")
provider = bridge.to_megatron_provider()
provider.tensor_model_parallel_size = 2
provider.finalize()
model = provider.provide_distributed_model()

# Export back to HF
bridge.save_hf_pretrained(model, "./hf_exports/llama")

# Training with recipes
from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.pretrain import pretrain

cfg = llama32_1b_pretrain_config(seq_length=1024)
pretrain(cfg, forward_step)
```

**Relationship with NeMo RL**: NeMo RL uses Megatron-Bridge as its Megatron training backend.

---

## 4. NeMo Evaluator

**Purpose**: Scalable model evaluation across 100+ benchmarks

**Components**:
- `nemo-evaluator`: Core evaluation engine
- `nemo-evaluator-launcher`: CLI and orchestration

**Supported Harnesses**:
- lm-evaluation-harness (MMLU, GSM8K, ARC, etc.)
- bigcode-evaluation-harness (HumanEval, MBPP)
- simple-evals (MATH-500, AIME)
- nemo-skills (AIME, GPQA)
- vlmevalkit (AI2D, ChartQA, MMMU)
- Many more...

**Usage Pattern**:
```bash
pip install nemo-evaluator-launcher

# Run evaluation
nemo-evaluator-launcher run \
  --config-dir examples/ \
  --config-name local_nvidia_nemotron_nano_9b_v2 \
  --override execution.output_dir=/output

# Check status
nemo-evaluator-launcher status <job_id>
```

---

## 5. NeMo Curator

**Purpose**: GPU-accelerated data curation

**Modalities**: Text, Image, Video, Audio

**Key Features**:
- Deduplication (exact, fuzzy MinHash, semantic)
- Quality filtering (30+ heuristic filters)
- Classification (fastText, GPU classifiers)
- Language detection

**Usage Pattern**:
```bash
pip install "nemo-curator[text_cuda12]"
python tutorials/quickstart.py
```

---

## 6. DataDesigner

**Purpose**: Synthetic data generation

**Features**:
- Statistical samplers
- LLM-based text generation
- Dependency-aware field generation
- Quality validation (Python, SQL, LLM-as-judge)

**Usage Pattern**:
```python
from data_designer.essentials import DataDesigner, DataDesignerConfigBuilder

data_designer = DataDesigner()
config_builder = DataDesignerConfigBuilder()
config_builder.add_column(...)
preview = data_designer.preview(config_builder=config_builder)
```

---

## 7. NeMo Gym

**Purpose**: RL training environments for LLMs

**Environment Types**:
- Agent: Calendar, Workplace Assistant, Google Search
- Coding: Code Gen, Mini SWE Agent
- Knowledge: MCQA, Equivalence LLM Judge
- Math: Math with Judge

**Usage Pattern**:
```bash
# Start resource servers
ng_run "+config_paths=[resource_server.yaml,model.yaml]"

# Collect rollouts
ng_collect_rollouts \
  +agent_name=example_agent \
  +input_jsonl_fpath=input.jsonl \
  +output_jsonl_fpath=output.jsonl
```

**Relationship with NeMo RL**: Gym environments integrate with NeMo RL for training.

---

## Workflow Overview

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Data Prep     │     │    Training     │     │   Evaluation    │
├─────────────────┤     ├─────────────────┤     ├─────────────────┤
│ NeMo Curator    │ --> │ NeMo RL         │ --> │ NeMo Evaluator  │
│ DataDesigner    │     │ (GRPO/DPO/SFT)  │     │                 │
│                 │     │                 │     │                 │
│                 │     │ NeMo AutoModel  │     │                 │
│                 │     │ (Pretrain/SFT)  │     │                 │
│                 │     │                 │     │                 │
│                 │     │ Megatron-Bridge │     │                 │
│                 │     │ (Conversion)    │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                              │
                              v
                        ┌─────────────────┐
                        │   NeMo Gym      │
                        │ (RL Environments)│
                        └─────────────────┘
```
