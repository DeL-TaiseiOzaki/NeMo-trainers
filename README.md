# NeMo Trainers

Post-training framework based on NVIDIA NeMo ecosystem.

## Features

- **GRPO/DPO/DAPO**: Reinforcement learning from human feedback
- **SFT**: Supervised fine-tuning with LoRA support
- **Pre-training**: Continued pre-training via Megatron-Bridge
- **Evaluation**: 100+ benchmarks via NeMo Evaluator

## Quick Start

### Installation

```bash
# Clone repository
git clone <repo-url> nemo-trainers
cd nemo-trainers

# Install dependencies
uv sync

# Install NeMo components (requires CUDA)
pip install nemo-rl  # or from source: https://github.com/NVIDIA-NeMo/RL
```

### Run Training

```bash
# GRPO training (math reasoning)
uv run src/nemo_trainers/grpo.py --config configs/rl/grpo/qwen2.5_1.5b_math.yaml

# With Slurm
./scripts/slurm/submit_grpo.sh configs/rl/grpo/qwen2.5_1.5b_math.yaml
```

## Project Structure

```
configs/          # YAML configurations
src/              # Python entry points
scripts/          # Shell scripts (local/slurm)
environments/     # NeMo Gym custom environments
prompts/          # Prompt templates
data/             # Dataset definitions
```

## Documentation

- [NeMo RL](https://docs.nvidia.com/nemo/rl/latest/)
- [Megatron-Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/)
- [NeMo Evaluator](https://github.com/NVIDIA-NeMo/Evaluator)

## License

Apache 2.0
