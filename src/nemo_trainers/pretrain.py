#!/usr/bin/env python3
"""Pre-training entry point using Megatron-Bridge."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pre-training with Megatron-Bridge")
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

    # TODO: Implement Megatron-Bridge pre-training integration
    # from megatron.bridge import ...
    print(f"[pretrain] Loading config: {config_path}")
    print(f"[pretrain] Overrides: {args.overrides}")
    raise NotImplementedError("Megatron-Bridge pre-training integration not yet implemented")


if __name__ == "__main__":
    main()
