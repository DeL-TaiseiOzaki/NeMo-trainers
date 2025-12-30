#!/usr/bin/env python3
"""GRPO (Group Relative Policy Optimization) entry point using NeMo RL."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GRPO training with NeMo RL")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML configuration file",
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

    # TODO: Implement NeMo RL GRPO integration
    # Example integration pattern:
    # from nemo_rl.algorithms.grpo import GRPOTrainer
    # from nemo_rl.utils.config import load_config
    #
    # config = load_config(config_path, overrides=args.overrides)
    # trainer = GRPOTrainer(config)
    # trainer.train()

    print(f"[grpo] Loading config: {config_path}")
    print(f"[grpo] Overrides: {args.overrides}")
    raise NotImplementedError("NeMo RL GRPO integration not yet implemented")


if __name__ == "__main__":
    main()
