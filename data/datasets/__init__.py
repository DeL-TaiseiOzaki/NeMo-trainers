"""Dataset definitions and loaders for NeMo Trainers.

This module provides dataset configurations and loaders for various training tasks.
Datasets can be loaded from HuggingFace Hub or local files in data/datasets/.

Supported dataset formats:
    - HuggingFace datasets (via dataset name)
    - Local JSONL files
    - Local Parquet files

Usage:
    # In config file:
    data:
      dataset_name: "nvidia/OpenMathInstruct-2"  # HuggingFace
      # or
      dataset_name: "data/datasets/custom.jsonl"  # Local file
"""

# Registry of commonly used datasets
DATASET_REGISTRY = {
    # Math reasoning datasets
    "math": {
        "openmathinstruct2": {
            "hf_name": "nvidia/OpenMathInstruct-2",
            "task": "grpo",
            "fields": ["problem", "solution"],
        },
        "gsm8k": {
            "hf_name": "gsm8k",
            "hf_subset": "main",
            "task": "grpo",
            "fields": ["question", "answer"],
        },
        "math_dataset": {
            "hf_name": "deepmind/math_dataset",
            "task": "grpo",
            "fields": ["question", "answer"],
        },
    },
    # SFT datasets
    "sft": {
        "squad": {
            "hf_name": "squad",
            "task": "sft",
            "fields": ["context", "question", "answers"],
        },
        "helpsteer3": {
            "hf_name": "nvidia/HelpSteer3",
            "task": "sft",
            "fields": ["messages"],
        },
        "dolly": {
            "hf_name": "databricks/databricks-dolly-15k",
            "task": "sft",
            "fields": ["instruction", "context", "response"],
        },
    },
    # DPO datasets (preference)
    "dpo": {
        "helpsteer3_dpo": {
            "hf_name": "nvidia/HelpSteer3",
            "task": "dpo",
            "fields": ["chosen", "rejected"],
        },
        "ultrafeedback": {
            "hf_name": "openbmb/UltraFeedback",
            "task": "dpo",
            "fields": ["chosen", "rejected"],
        },
    },
}


def get_dataset_info(dataset_name: str) -> dict | None:
    """Get dataset info from registry.

    Args:
        dataset_name: Dataset name or HuggingFace path.

    Returns:
        Dataset info dict or None if not found.
    """
    for category in DATASET_REGISTRY.values():
        for name, info in category.items():
            if name == dataset_name or info.get("hf_name") == dataset_name:
                return info
    return None


def list_datasets(task: str | None = None) -> list[str]:
    """List available datasets.

    Args:
        task: Optional task filter (grpo, sft, dpo).

    Returns:
        List of dataset names.
    """
    datasets = []
    for category, category_datasets in DATASET_REGISTRY.items():
        for name, info in category_datasets.items():
            if task is None or info.get("task") == task:
                datasets.append(f"{category}/{name}")
    return datasets
