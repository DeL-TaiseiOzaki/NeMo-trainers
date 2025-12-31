"""NeMo Trainers - LLM Training Framework.

This package provides trainers for various LLM training algorithms:
- SFT (Supervised Fine-Tuning)
- GRPO (Group Relative Policy Optimization)
- DPO (Direct Preference Optimization)
- Pretrain (Continued Pre-training)

Usage:
    # Via CLI
    uv run trainer.py --config configs/sft_llama3_8b.yaml

    # Programmatically (use importlib for hyphenated package name)
    import importlib
    nemo_trainers = importlib.import_module("nemo-trainers")
    nemo_trainers.run_sft(config)
"""

__version__ = "0.1.0"

from .dpo import run_dpo
from .grpo import run_grpo
from .pretrain import run_pretrain
from .sft import run_sft

__all__ = [
    "__version__",
    "run_sft",
    "run_grpo",
    "run_dpo",
    "run_pretrain",
]
