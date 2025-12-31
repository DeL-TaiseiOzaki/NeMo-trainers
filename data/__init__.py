"""Data module for NeMo Trainers.

This package provides data loading, preprocessing, and caching utilities.
All training data must be downloaded and saved locally as JSONL before training.

Structure:
    data/
    ├── __init__.py          # This file
    ├── prepare.py           # Data download script
    ├── datasets/            # Downloaded datasets (JSONL files, gitignored)
    │   ├── openmathinstruct2/
    │   │   └── train.jsonl
    │   └── squad/
    │       └── train.jsonl
    └── processors/          # Data preprocessing utilities

Usage:
    # Step 1: Prepare data (download from HuggingFace and save as JSONL)
    ./scripts/prepare_data.sh nvidia/OpenMathInstruct-2
    ./scripts/prepare_data.sh squad

    # Step 2: Use processors to load and process data
    from data.processors import MathDataProcessor, SFTDataProcessor

    processor = MathDataProcessor(prompt_file="prompts/system/math_cot.txt")
    data = processor.load("data/datasets/openmathinstruct2/train.jsonl")
"""

from data.datasets import DATASET_REGISTRY, get_dataset_info, list_datasets
from data.processors import (
    BaseDataProcessor,
    DPODataProcessor,
    MathDataProcessor,
    SFTDataProcessor,
    load_jsonl,
    save_jsonl,
)

__all__ = [
    # Dataset utilities
    "DATASET_REGISTRY",
    "get_dataset_info",
    "list_datasets",
    # Data processors
    "BaseDataProcessor",
    "MathDataProcessor",
    "SFTDataProcessor",
    "DPODataProcessor",
    # I/O utilities
    "load_jsonl",
    "save_jsonl",
]
