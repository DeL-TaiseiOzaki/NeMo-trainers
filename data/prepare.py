#!/usr/bin/env python3
"""Data preparation script for NeMo-trainers.

Downloads datasets from HuggingFace and saves as local JSON files.
All training data must be prepared locally before training.

Usage:
    python -m data.prepare nvidia/OpenMathInstruct-2
    python -m data.prepare squad --split train --max-samples 10000
"""

import argparse
import json
import sys
from pathlib import Path


def download_and_save(
    dataset_name: str,
    output_dir: Path,
    split: str = "train",
    subset: str | None = None,
    max_samples: int | None = None,
    seed: int = 42,
) -> Path:
    """Download dataset from HuggingFace and save as JSON.

    Args:
        dataset_name: HuggingFace dataset name.
        output_dir: Output directory.
        split: Dataset split to download.
        subset: Dataset subset/config name.
        max_samples: Maximum number of samples.
        seed: Random seed for sampling.

    Returns:
        Path to saved JSON file.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: 'datasets' library is required.")
        print("Install with: pip install datasets")
        sys.exit(1)

    print(f"Loading dataset: {dataset_name}")
    if subset:
        print(f"  Subset: {subset}")
    print(f"  Split: {split}")

    # Load dataset
    try:
        if subset:
            dataset = load_dataset(dataset_name, subset, split=split, trust_remote_code=True)
        else:
            dataset = load_dataset(dataset_name, split=split, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    print(f"  Loaded {len(dataset)} samples")

    # Sample if max_samples specified
    if max_samples and len(dataset) > max_samples:
        print(f"  Sampling {max_samples} samples (seed={seed})")
        dataset = dataset.shuffle(seed=seed).select(range(max_samples))

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as JSON Lines
    output_file = output_dir / f"{split}.jsonl"
    print(f"Saving to: {output_file}")

    with open(output_file, "w", encoding="utf-8") as f:
        for example in dataset:
            # Convert to serializable format
            serializable = {}
            for key, value in example.items():
                if hasattr(value, "tolist"):
                    serializable[key] = value.tolist()
                else:
                    serializable[key] = value
            f.write(json.dumps(serializable, ensure_ascii=False) + "\n")

    print(f"  Saved {len(dataset)} samples to {output_file}")

    # Save metadata
    metadata_file = output_dir / "metadata.json"
    metadata = {
        "source": dataset_name,
        "subset": subset,
        "split": split,
        "num_samples": len(dataset),
        "max_samples": max_samples,
        "seed": seed,
        "columns": list(dataset.column_names) if hasattr(dataset, "column_names") else [],
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"  Saved metadata to {metadata_file}")

    return output_file


def get_default_output_dir(dataset_name: str) -> Path:
    """Get default output directory for dataset.

    Args:
        dataset_name: HuggingFace dataset name.

    Returns:
        Default output directory path.
    """
    # Convert dataset name to directory name
    # nvidia/OpenMathInstruct-2 -> openmathinstruct2
    name = dataset_name.split("/")[-1].lower().replace("-", "").replace("_", "")
    return Path("data/datasets") / name


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Download dataset from HuggingFace and save as local JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m data.prepare nvidia/OpenMathInstruct-2
  python -m data.prepare gsm8k --subset main --split test
  python -m data.prepare squad --max-samples 10000
  python -m data.prepare nvidia/HelpSteer3 --output data/datasets/helpsteer3
        """,
    )
    parser.add_argument("dataset_name", help="HuggingFace dataset name")
    parser.add_argument("--split", default="train", help="Dataset split (default: train)")
    parser.add_argument("--subset", help="Dataset subset/config name")
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument("--max-samples", type=int, help="Maximum number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()

    # Determine output directory
    output_dir = args.output or get_default_output_dir(args.dataset_name)

    # Download and save
    output_file = download_and_save(
        dataset_name=args.dataset_name,
        output_dir=output_dir,
        split=args.split,
        subset=args.subset,
        max_samples=args.max_samples,
        seed=args.seed,
    )

    print()
    print("=" * 50)
    print("Data preparation completed!")
    print(f"Output: {output_file}")
    print()
    print("Update your config to use local data:")
    print(f'  dataset_path: "{output_file}"')
    print("=" * 50)


if __name__ == "__main__":
    main()
