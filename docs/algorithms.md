# Training Algorithms

## Overview

| Algorithm | Purpose | Use Case |
|-----------|---------|----------|
| **SFT** | Supervised Fine-Tuning | Instruction tuning, task adaptation |
| **GRPO** | Group Relative Policy Optimization | RL-based reasoning (math, code) |
| **DPO** | Direct Preference Optimization | Preference alignment |
| **Pretrain** | Continued Pre-training | Domain adaptation |

---

## SFT (Supervised Fine-Tuning)

### Description

Standard supervised learning on input-output pairs. Used for:
- Instruction tuning
- Chat model training
- Task-specific adaptation

### Config Example

```yaml
algorithm: sft
backend: dtensor

sft:
  max_num_epochs: 3
  seed: 42

policy:
  model_name: "meta-llama/Meta-Llama-3-8B"
  train_global_batch_size: 64
  precision: "bfloat16"

data:
  dataset_path: "data/datasets/squad/train.jsonl"
  val_dataset_path: "data/datasets/squad/validation.jsonl"
```

### Data Format

```json
{"messages": [
  {"role": "user", "content": "What is the capital of France?"},
  {"role": "assistant", "content": "Paris is the capital of France."}
]}
```

---

## GRPO (Group Relative Policy Optimization)

### Description

Reinforcement learning algorithm for improving reasoning capabilities. Key features:
- Group-based advantage estimation
- On-policy training
- Reward model or verifier-based feedback

### Config Example

```yaml
algorithm: grpo
backend: dtensor

grpo:
  num_prompts_per_step: 32
  num_generations_per_prompt: 16
  max_num_steps: 100000
  seed: 42

policy:
  model_name: "Qwen/Qwen2.5-1.5B"
  train_global_batch_size: 64

data:
  dataset_name: "nvidia/OpenMathInstruct-2"
```

### Data Format

```json
{"problem": "Solve: 2x + 3 = 7", "expected_answer": "2"}
```

### Math Environment

GRPO uses a math verifier environment that:
1. Generates multiple solutions per problem
2. Verifies correctness against expected answer
3. Computes group-relative advantages

---

## DPO (Direct Preference Optimization)

### Description

Learns from preference pairs without explicit reward modeling. Key features:
- Stable training (no reward model needed)
- Reference model for KL regularization
- Preference pair format

### Config Example

```yaml
algorithm: dpo
backend: dtensor

dpo:
  max_num_epochs: 1
  beta: 0.1          # KL penalty coefficient
  seed: 42

policy:
  model_name: "meta-llama/Meta-Llama-3-8B"
  train_global_batch_size: 32
```

### Data Format

```json
{
  "messages": [{"role": "user", "content": "Write a poem"}],
  "chosen": [{"role": "assistant", "content": "Roses are red..."}],
  "rejected": [{"role": "assistant", "content": "I cannot write poems"}]
}
```

### Beta Parameter

- **Higher beta** (0.5+): Stronger KL penalty, stays closer to reference
- **Lower beta** (0.01-0.1): More aggressive optimization toward preferences
- **Typical range**: 0.1 - 0.5

---

## Pretrain (Continued Pre-training)

### Description

Continued pre-training on domain-specific data. Two backends available:
- **DTensor**: NeMo AutoModel with FSDP2
- **Megatron**: Megatron-Bridge with Megatron-Core

### Config Example

```yaml
algorithm: pretrain
backend: dtensor      # or megatron

pretrain:
  max_num_epochs: 1
  max_num_steps: 10000
  seed: 42

policy:
  model_name: "meta-llama/Meta-Llama-3-8B"
  train_global_batch_size: 64
  max_total_sequence_length: 4096
```

### Data Format

Plain text or tokenized sequences:

```json
{"text": "This is a document for continued pre-training..."}
```

### Backend Comparison

| Aspect | DTensor | Megatron |
|--------|---------|----------|
| Parallelism | FSDP2, TP, CP | TP, PP, SP, EP |
| Setup | Simpler | More complex |
| Performance | Good | Optimal for large scale |
| Flexibility | HF model compatible | Requires conversion |

---

## Algorithm Selection Guide

```
┌─────────────────────────────────────────────────────────────┐
│                  Which algorithm to use?                     │
└─────────────────────────────────────────────────────────────┘
                              │
                              v
              ┌───────────────────────────────┐
              │ Do you have preference pairs? │
              └───────────────────────────────┘
                    │                │
                   Yes              No
                    │                │
                    v                v
               ┌───────┐    ┌────────────────────┐
               │  DPO  │    │ Need reasoning/RL? │
               └───────┘    └────────────────────┘
                                  │          │
                                 Yes        No
                                  │          │
                                  v          v
                             ┌───────┐  ┌──────────────────┐
                             │ GRPO  │  │ Supervised data? │
                             └───────┘  └──────────────────┘
                                              │          │
                                             Yes        No
                                              │          │
                                              v          v
                                         ┌───────┐  ┌──────────┐
                                         │  SFT  │  │ Pretrain │
                                         └───────┘  └──────────┘
```
