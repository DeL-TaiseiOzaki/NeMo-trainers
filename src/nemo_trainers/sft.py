#!/usr/bin/env python3
"""Supervised Fine-Tuning entry point."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Supervised Fine-Tuning")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--backend",
        choices=["nemo_rl", "megatron"],
        default="nemo_rl",
        help="Training backend to use (default: nemo_rl)",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Config overrides in key=value format",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    print(f"[sft] Loading config: {config_path}")
    print(f"[sft] Backend: {args.backend}")
    print(f"[sft] Overrides: {args.overrides}")

    if args.backend == "nemo_rl":
        # TODO: Implement NeMo RL SFT integration
        # from nemo_rl.algorithms import SFTTrainer
        raise NotImplementedError("NeMo RL SFT integration not yet implemented")
    else:
        # TODO: Implement Megatron-Bridge SFT integration
        # from megatron.bridge import ...
        raise NotImplementedError("Megatron-Bridge SFT integration not yet implemented")


if __name__ == "__main__":
    main()
