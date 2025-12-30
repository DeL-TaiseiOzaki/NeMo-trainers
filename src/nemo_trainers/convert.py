#!/usr/bin/env python3
"""Checkpoint conversion utility (HuggingFace <-> Megatron)."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert checkpoints between formats")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input checkpoint",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to output checkpoint",
    )
    parser.add_argument(
        "--direction",
        choices=["hf_to_megatron", "megatron_to_hf", "dcp_to_hf"],
        required=True,
        help="Conversion direction",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="Model name/type for conversion",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input checkpoint not found: {args.input}")

    # TODO: Implement checkpoint conversion using Megatron-Bridge
    # from megatron.bridge.convert import convert_checkpoint

    print(f"[convert] Input: {args.input}")
    print(f"[convert] Output: {args.output}")
    print(f"[convert] Direction: {args.direction}")
    print(f"[convert] Model: {args.model_name}")
    raise NotImplementedError("Checkpoint conversion not yet implemented")


if __name__ == "__main__":
    main()
