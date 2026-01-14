#!/usr/bin/env python3
"""NeMo Trainers - Unified Training Entry Point.

This script provides a single entry point for all training algorithms:
- SFT (Supervised Fine-Tuning)
- GRPO (Group Relative Policy Optimization)
- DPO (Direct Preference Optimization)
- Pretrain (Continued Pre-training)

Usage:
    uv run python trainer.py --config configs/sft_llama3_8b.yaml
    uv run python trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml
    uv run python trainer.py --config configs/dpo_llama3_8b_helpsteer.yaml
    uv run python trainer.py --config configs/pretrain_llama3_8b.yaml

    # With overrides
    uv run python trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml \\
        grpo.max_steps=50000 \\
        cluster.gpus_per_node=4
"""

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

# Note: nemo-trainers modules are imported lazily in run_training()
# to avoid loading all algorithms (dpo, grpo, sft, pretrain) at startup

# Register custom resolvers
OmegaConf.register_new_resolver("mul", lambda a, b: a * b, replace=True)
OmegaConf.register_new_resolver("max", lambda a, b: max(a, b), replace=True)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="NeMo Trainers - Unified Training Entry Point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run trainer.py --config configs/sft_llama3_8b.yaml
  uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml
  uv run trainer.py --config configs/dpo_llama3_8b_helpsteer.yaml
  uv run trainer.py --config configs/pretrain_llama3_8b.yaml

  # With overrides
  uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml \\
      grpo.max_steps=50000
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )

    args, overrides = parser.parse_known_args()
    return args, overrides


def load_config(config_path: str, overrides: list[str]) -> dict[str, Any]:
    """Load and merge configuration.

    Args:
        config_path: Path to YAML config file.
        overrides: List of CLI overrides in key=value format.

    Returns:
        Merged configuration dictionary.
    """
    from nemo_rl.utils.config import load_config as nemo_load_config
    from nemo_rl.utils.config import parse_hydra_overrides

    config = nemo_load_config(config_path)
    print(f"📄 Loaded configuration from: {config_path}")

    if overrides:
        print(f"📝 CLI overrides: {overrides}")
        config = parse_hydra_overrides(config, overrides)

    return OmegaConf.to_container(config, resolve=True)


def detect_algorithm(config: dict[str, Any]) -> str:
    """Detect training algorithm from config.

    Args:
        config: Configuration dictionary.

    Returns:
        Algorithm name: 'sft', 'grpo', 'dpo', or 'pretrain'.

    Raises:
        ValueError: If algorithm cannot be detected.
    """
    # Check for explicit algorithm field
    if "algorithm" in config:
        return config["algorithm"].lower()

    # Auto-detect from config sections
    if "pretrain" in config:
        return "pretrain"
    elif "grpo" in config:
        return "grpo"
    elif "dpo" in config:
        return "dpo"
    elif "sft" in config:
        return "sft"
    else:
        raise ValueError(
            "Cannot detect training algorithm. "
            "Please specify 'algorithm: sft|grpo|dpo|pretrain' in config or "
            "ensure the config has the appropriate section."
        )


def run_training(algorithm: str, config: dict[str, Any]) -> None:
    """Run training for the specified algorithm.

    Args:
        algorithm: Algorithm name ('sft', 'grpo', 'dpo', 'pretrain').
        config: Configuration dictionary.
    """
    print("\n" + "=" * 60)
    print(f"Algorithm: {algorithm.upper()}")
    print("=" * 60)

    if algorithm == "sft":
        sft_module = importlib.import_module("nemo-trainers.sft")
        sft_module.run_sft(config)
    elif algorithm == "grpo":
        grpo_module = importlib.import_module("nemo-trainers.grpo")
        grpo_module.run_grpo(config)
    elif algorithm == "dpo":
        dpo_module = importlib.import_module("nemo-trainers.dpo")
        dpo_module.run_dpo(config)
    elif algorithm == "pretrain":
        pretrain_module = importlib.import_module("nemo-trainers.pretrain")
        pretrain_module.run_pretrain(config)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


def main() -> int:
    """Main entry point."""
    print("\n" + "=" * 60)
    print("🚀 NeMo Trainers")
    print("=" * 60)

    # Parse arguments
    args, overrides = parse_args()

    # Check config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        return 1

    try:
        # Load config
        config = load_config(str(config_path), overrides)

        # Detect algorithm
        algorithm = detect_algorithm(config)
        print(f"\n🔍 Detected algorithm: {algorithm.upper()}")

        # Run training
        run_training(algorithm, config)

        return 0

    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
