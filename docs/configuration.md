# Configuration Guide

## Config Format

All configs use NeMo RL compatible YAML format with two required top-level fields:

```yaml
algorithm: sft        # Required: sft, grpo, dpo, pretrain
backend: dtensor      # Required: dtensor or megatron
```

## Common Sections

### Policy (Model)

```yaml
policy:
  model_name: "meta-llama/Meta-Llama-3-8B"   # HuggingFace model name
  tokenizer:
    name: ${policy.model_name}               # Tokenizer (defaults to model)
  precision: "bfloat16"                      # fp32, fp16, bfloat16
  train_global_batch_size: 64                # Total batch size
  train_micro_batch_size: 1                  # Per-GPU batch size
  max_total_sequence_length: 4096            # Max sequence length
  max_grad_norm: 1.0                         # Gradient clipping

  # DTensor parallelism
  dtensor_cfg:
    enabled: true
    tensor_parallel_size: 1
    context_parallel_size: 1
    sequence_parallel: false

  # Megatron parallelism
  megatron_cfg:
    enabled: false
    tensor_model_parallel_size: 1
    pipeline_model_parallel_size: 1
```

### Optimizer

```yaml
policy:
  optimizer:
    name: "torch.optim.AdamW"
    kwargs:
      lr: 1.0e-5
      weight_decay: 0.1
      betas: [0.9, 0.95]
      eps: 1e-8

  scheduler:
    warmup_iters: 100
    decay_style: "cosine"        # cosine, linear
    min_lr: 1.0e-6
```

### Data

```yaml
data:
  dataset_path: "data/datasets/squad/train.jsonl"
  val_dataset_path: "data/datasets/squad/validation.jsonl"
  max_input_seq_length: ${policy.max_total_sequence_length}
  shuffle: true
  num_workers: 4
  add_bos: true
  add_eos: true
```

### Cluster

```yaml
cluster:
  gpus_per_node: 8
  num_nodes: 1
```

### Checkpointing

```yaml
checkpointing:
  enabled: true
  checkpoint_dir: "outputs/checkpoints/sft"
  save_period: 1000               # Steps between saves
```

### Logger

```yaml
logger:
  log_dir: "outputs/logs"
  log_interval: 10
  wandb_enabled: true
  tensorboard_enabled: false
  wandb:
    project: "nemo-trainers"
    name: "sft-llama3-8b"
```

## Algorithm-Specific Sections

### SFT

```yaml
sft:
  max_num_epochs: 3
  seed: 42
```

### GRPO

```yaml
grpo:
  num_prompts_per_step: 32
  num_generations_per_prompt: 16
  max_num_steps: 100000
  seed: 42
```

### DPO

```yaml
dpo:
  max_num_epochs: 1
  beta: 0.1                       # KL penalty coefficient
  seed: 42
```

### Pretrain

```yaml
pretrain:
  max_num_epochs: 1
  max_num_steps: 10000
  seed: 42
```

## Variable References

Use `${section.key}` to reference other config values:

```yaml
policy:
  model_name: "meta-llama/Meta-Llama-3-8B"
  tokenizer:
    name: ${policy.model_name}    # References model_name

data:
  max_input_seq_length: ${policy.max_total_sequence_length}
```

## CLI Override Syntax

Override any config value:

```bash
uv run trainer.py --config config.yaml \
    policy.model_name="Qwen/Qwen2.5-1.5B" \
    cluster.gpus_per_node=4 \
    grpo.max_num_steps=50000
```

## Config Files Location

```
configs/
├── sft_llama3_8b.yaml              # SFT
├── grpo_qwen2.5_1.5b_math.yaml     # GRPO
├── dpo_llama3_8b_helpsteer.yaml    # DPO
├── pretrain_llama3_8b_dtensor.yaml # Pretrain (DTensor)
├── pretrain_llama3_8b_megatron.yaml # Pretrain (Megatron)
└── base_*.yaml                      # Shared base configs
```
