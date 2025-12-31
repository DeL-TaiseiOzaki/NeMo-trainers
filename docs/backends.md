# Training Backends

## Overview

NeMo Trainers supports two training backends:

| Backend | Library | Parallelism | Use Case |
|---------|---------|-------------|----------|
| **DTensor** | NeMo AutoModel / FSDP2 | FSDP2, TP, CP, SP | General training |
| **Megatron** | Megatron-Bridge | TP, PP, SP, EP | Large-scale training |

---

## Backend Selection

Set the backend in your config file:

```yaml
backend: dtensor    # or megatron
```

---

## DTensor Backend

### Description

Uses PyTorch's DTensor and FSDP2 for distributed training. Powered by NeMo AutoModel.

### Features

- Day-0 Hugging Face model support
- Automatic sharding and parallelism
- Simpler setup and debugging
- Good performance for most use cases

### Parallelism Options

```yaml
policy:
  dtensor_cfg:
    enabled: true
    tensor_parallel_size: 1      # TP: Split layers across GPUs
    context_parallel_size: 1     # CP: Split context/sequence
    sequence_parallel: false     # SP: Sequence-level parallelism
```

### When to Use

- Training models < 70B parameters
- Single-node or small multi-node clusters
- Rapid prototyping and experimentation
- Hugging Face model fine-tuning

---

## Megatron Backend

### Description

Uses Megatron-Core via Megatron-Bridge for optimized large-scale training.

### Features

- Maximum performance at scale
- Pipeline parallelism for very large models
- Optimized communication patterns
- Expert parallelism for MoE models

### Parallelism Options

```yaml
policy:
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 2    # TP: Layer parallelism
    pipeline_model_parallel_size: 2  # PP: Pipeline stages
    sequence_parallel: true          # SP: Activation recomputation
    expert_model_parallel_size: 1    # EP: For MoE models
```

### When to Use

- Training models > 70B parameters
- Large multi-node clusters (100+ GPUs)
- Maximum training throughput required
- Production-scale training runs

---

## Parallelism Comparison

### Tensor Parallel (TP)

Splits individual layers across GPUs.

```
GPU 0: Layer weights [:, :N/2]
GPU 1: Layer weights [:, N/2:]
```

### Pipeline Parallel (PP)

Splits model into sequential stages.

```
GPU 0-3: Layers 0-7   (Stage 1)
GPU 4-7: Layers 8-15  (Stage 2)
```

### Context Parallel (CP)

Splits sequence/context across GPUs.

```
GPU 0: Tokens 0-2047
GPU 1: Tokens 2048-4095
```

### Sequence Parallel (SP)

Enables activation recomputation with distributed activations.

---

## Performance Guidelines

### Small Models (< 7B)

```yaml
backend: dtensor
policy:
  dtensor_cfg:
    tensor_parallel_size: 1
```

### Medium Models (7B - 70B)

```yaml
backend: dtensor
policy:
  dtensor_cfg:
    tensor_parallel_size: 2   # or 4
    context_parallel_size: 1
```

### Large Models (> 70B)

```yaml
backend: megatron
policy:
  megatron_cfg:
    tensor_model_parallel_size: 4
    pipeline_model_parallel_size: 2
    sequence_parallel: true
```

---

## Backend-Specific Config Examples

### DTensor for SFT

```yaml
algorithm: sft
backend: dtensor

policy:
  model_name: "meta-llama/Meta-Llama-3-8B"
  dtensor_cfg:
    enabled: true
    tensor_parallel_size: 1
```

### Megatron for Pretrain

```yaml
algorithm: pretrain
backend: megatron

policy:
  model_name: "meta-llama/Meta-Llama-3-8B"
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 2
    pipeline_model_parallel_size: 1
```

---

## Troubleshooting

### DTensor Issues

| Issue | Solution |
|-------|----------|
| OOM | Reduce `train_micro_batch_size` |
| Slow training | Enable `tensor_parallel_size` |
| Gradient issues | Check `max_grad_norm` |

### Megatron Issues

| Issue | Solution |
|-------|----------|
| Checkpoint load error | Use Megatron-Bridge conversion |
| PP communication timeout | Increase timeout or reduce PP size |
| MoE imbalance | Adjust expert routing |
