"""NeMo Trainers - LLM Training Framework.

This package provides trainers for various LLM training algorithms:
- SFT (Supervised Fine-Tuning)
- GRPO (Group Relative Policy Optimization)
- DPO (Direct Preference Optimization)
- Pretrain (Continued Pre-training)

Usage:
    # Via CLI
    uv run python trainer.py --config configs/sft_llama3_8b.yaml

    # Programmatically (use importlib for hyphenated package name)
    import importlib
    sft_module = importlib.import_module("nemo-trainers.sft")
    sft_module.run_sft(config)
"""

__version__ = "0.1.0"

# Lazy imports to avoid loading all heavy dependencies (Ray, vLLM, etc.)
# at package import time. Each algorithm module is imported only when accessed.


def __getattr__(name: str):
    """Lazy import of algorithm functions."""
    if name == "run_sft":
        from .sft import run_sft

        return run_sft
    elif name == "run_grpo":
        from .grpo import run_grpo

        return run_grpo
    elif name == "run_dpo":
        from .dpo import run_dpo

        return run_dpo
    elif name == "run_pretrain":
        from .pretrain import run_pretrain

        return run_pretrain
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "run_sft",
    "run_grpo",
    "run_dpo",
    "run_pretrain",
]
