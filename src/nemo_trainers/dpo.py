#!/usr/bin/env python3
"""DPO (Direct Preference Optimization) entry point using NeMo RL."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DPO training with NeMo RL")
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

    # TODO: Implement NeMo RL DPO integration
    # from nemo_rl.algorithms.dpo import DPOTrainer

    print(f"[dpo] Loading config: {config_path}")
    print(f"[dpo] Overrides: {args.overrides}")
    raise NotImplementedError("NeMo RL DPO integration not yet implemented")


if __name__ == "__main__":
    main()
