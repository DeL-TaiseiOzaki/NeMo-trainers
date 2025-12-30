#!/usr/bin/env python3
"""Evaluation entry point using NeMo Evaluator."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model evaluation with NeMo Evaluator")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to model checkpoint (overrides config)",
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

    # TODO: Implement NeMo Evaluator integration
    # from nemo_evaluator import EvaluationRunner

    print(f"[evaluate] Loading config: {config_path}")
    print(f"[evaluate] Checkpoint: {args.checkpoint}")
    print(f"[evaluate] Overrides: {args.overrides}")
    raise NotImplementedError("NeMo Evaluator integration not yet implemented")


if __name__ == "__main__":
    main()
