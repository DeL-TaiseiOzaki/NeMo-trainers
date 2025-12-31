"""Data preprocessing utilities for NeMo Trainers.

This module provides data processors for common datasets used in LLM training.
All data must be prepared locally (as JSON/JSONL) before training.

Usage:
    from data.processors import MathDataProcessor, SFTDataProcessor

    # Load from local JSONL file
    processor = MathDataProcessor(prompt_file="prompts/system/math_cot.txt")
    data = processor.load("data/datasets/openmathinstruct2/train.jsonl")
"""

import json
from pathlib import Path
from typing import Iterator

__all__ = [
    "BaseDataProcessor",
    "MathDataProcessor",
    "SFTDataProcessor",
    "load_jsonl",
    "save_jsonl",
]


def load_jsonl(path: str | Path) -> list[dict]:
    """Load data from JSONL file.

    Args:
        path: Path to JSONL file.

    Returns:
        List of examples.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Iterate over JSONL file (memory efficient).

    Args:
        path: Path to JSONL file.

    Yields:
        Examples one by one.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def save_jsonl(data: list[dict], path: str | Path) -> None:
    """Save data to JSONL file.

    Args:
        data: List of examples.
        path: Path to output file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for example in data:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


class BaseDataProcessor:
    """Base class for data processors.

    All data processors load from local JSONL files.
    Use scripts/prepare_data.sh to download data from HuggingFace first.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        """Initialize data processor.

        Args:
            cache_dir: Directory to cache processed data.
        """
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def load(self, dataset_path: str | Path) -> list[dict]:
        """Load dataset from local JSONL file.

        Args:
            dataset_path: Path to local JSONL file.

        Returns:
            List of examples.
        """
        return load_jsonl(dataset_path)

    def iter_load(self, dataset_path: str | Path) -> Iterator[dict]:
        """Iterate over dataset (memory efficient).

        Args:
            dataset_path: Path to local JSONL file.

        Yields:
            Examples one by one.
        """
        return iter_jsonl(dataset_path)

    def process(self, example: dict) -> dict:
        """Process a single example.

        Args:
            example: Raw example from dataset.

        Returns:
            Processed example.
        """
        raise NotImplementedError

    def process_all(self, dataset_path: str | Path) -> list[dict]:
        """Load and process all examples.

        Args:
            dataset_path: Path to local JSONL file.

        Returns:
            List of processed examples.
        """
        data = self.load(dataset_path)
        return [self.process(ex) for ex in data]


class MathDataProcessor(BaseDataProcessor):
    """Data processor for math reasoning datasets.

    Supported local formats (after prepare_data.sh):
        - data/datasets/openmathinstruct2/train.jsonl
        - data/datasets/gsm8k/train.jsonl
        - data/datasets/math/train.jsonl
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        prompt_file: str | Path | None = None,
    ):
        """Initialize math data processor.

        Args:
            cache_dir: Directory to cache processed data.
            prompt_file: Path to system prompt template (e.g., prompts/system/math_cot.txt).
        """
        super().__init__(cache_dir)
        self.prompt_template = ""
        if prompt_file:
            prompt_path = Path(prompt_file)
            if prompt_path.exists():
                self.prompt_template = prompt_path.read_text().strip()

    def process(self, example: dict) -> dict:
        """Process math example with Chain-of-Thought format.

        Args:
            example: Raw example with 'problem'/'question' and 'solution'/'answer' fields.

        Returns:
            Processed example with formatted prompt.
        """
        problem = example.get("problem", example.get("question", ""))
        solution = example.get("solution", example.get("answer", ""))

        # Build prompt with system message
        if self.prompt_template:
            prompt = f"{self.prompt_template}\n\nProblem: {problem}"
        else:
            prompt = f"Problem: {problem}"

        return {
            "prompt": prompt,
            "completion": solution,
            "problem": problem,  # Keep original for reference
        }


class SFTDataProcessor(BaseDataProcessor):
    """Data processor for SFT datasets.

    Supported local formats (after prepare_data.sh):
        - data/datasets/squad/train.jsonl
        - data/datasets/helpsteer3/train.jsonl
        - data/datasets/dolly/train.jsonl
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        chat_template: str | Path | None = None,
        add_bos: bool = True,
        add_eos: bool = True,
    ):
        """Initialize SFT data processor.

        Args:
            cache_dir: Directory to cache processed data.
            chat_template: Path to Jinja2 chat template (e.g., prompts/templates/llama3_chat.jinja).
            add_bos: Whether to add BOS token.
            add_eos: Whether to add EOS token.
        """
        super().__init__(cache_dir)
        self.chat_template = None
        if chat_template:
            template_path = Path(chat_template)
            if template_path.exists():
                self.chat_template = template_path.read_text()
        self.add_bos = add_bos
        self.add_eos = add_eos

    def process(self, example: dict) -> dict:
        """Process SFT example into chat format.

        Args:
            example: Raw example with conversation data.

        Returns:
            Processed example with formatted messages.
        """
        # Handle different input formats
        if "messages" in example:
            messages = example["messages"]
        elif "context" in example and "question" in example:
            # SQuAD format
            answers = example.get("answers", {})
            if isinstance(answers, dict):
                answer_text = answers.get("text", [""])[0] if answers.get("text") else ""
            else:
                answer_text = str(answers)

            messages = [
                {
                    "role": "user",
                    "content": f"Context: {example['context']}\n\nQuestion: {example['question']}",
                },
                {"role": "assistant", "content": answer_text},
            ]
        elif "instruction" in example:
            # Dolly/Alpaca format
            context = example.get("context", example.get("input", ""))
            if context:
                user_content = f"{example['instruction']}\n\nContext: {context}"
            else:
                user_content = example["instruction"]

            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": example.get("response", example.get("output", ""))},
            ]
        else:
            # Generic prompt/completion format
            messages = [
                {"role": "user", "content": example.get("input", example.get("prompt", ""))},
                {"role": "assistant", "content": example.get("output", example.get("completion", ""))},
            ]

        return {"messages": messages}


class DPODataProcessor(BaseDataProcessor):
    """Data processor for DPO (preference) datasets.

    Supported local formats (after prepare_data.sh):
        - data/datasets/helpsteer3/train.jsonl
        - data/datasets/ultrafeedback/train.jsonl
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        chat_template: str | Path | None = None,
    ):
        """Initialize DPO data processor.

        Args:
            cache_dir: Directory to cache processed data.
            chat_template: Path to Jinja2 chat template.
        """
        super().__init__(cache_dir)
        self.chat_template = None
        if chat_template:
            template_path = Path(chat_template)
            if template_path.exists():
                self.chat_template = template_path.read_text()

    def process(self, example: dict) -> dict:
        """Process DPO example into preference format.

        Args:
            example: Raw example with 'chosen' and 'rejected' fields.

        Returns:
            Processed example with preference pair.
        """
        return {
            "prompt": example.get("prompt", example.get("instruction", "")),
            "chosen": example.get("chosen", ""),
            "rejected": example.get("rejected", ""),
        }
