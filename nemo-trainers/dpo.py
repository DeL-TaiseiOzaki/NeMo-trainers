#!/usr/bin/env python3
"""DPO (Direct Preference Optimization) trainer for NeMo Trainers.

This module wraps NeMo RL's DPO implementation.

Usage:
    from nemo_trainers.dpo import run_dpo
    run_dpo(config)

Backend selection (in config):
    backend: dtensor  # Default, uses FSDP2
    backend: megatron # Uses Megatron-Core
"""

import pprint
import warnings
from typing import Any, Optional

from omegaconf import OmegaConf
from transformers import AutoTokenizer

from nemo_rl.algorithms.dpo import MasterConfig, dpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data import DataConfig

from .utils import configure_backend
from nemo_rl.data.datasets import AllTaskProcessedDataset, load_preference_dataset
from nemo_rl.data.datasets.preference_datasets import PreferenceDataset
from nemo_rl.data.interfaces import DatumSpec, TaskDataSpec
from nemo_rl.data.llm_message_utils import get_formatted_message_log
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.utils.logger import get_next_experiment_dir


def dpo_preprocessor(
    datum_dict: dict[str, Any],
    task_data_spec: TaskDataSpec,
    tokenizer: AutoTokenizer,
    max_seq_length: int,
    idx: int,
) -> DatumSpec:
    """Process a datum dictionary for DPO training."""
    assert len(datum_dict["completions"]) == 2, "DPO requires exactly two completions"

    # Lower rank is preferred
    if datum_dict["completions"][0]["rank"] < datum_dict["completions"][1]["rank"]:
        chosen_completion = datum_dict["completions"][0]
        rejected_completion = datum_dict["completions"][1]
    elif datum_dict["completions"][0]["rank"] > datum_dict["completions"][1]["rank"]:
        chosen_completion = datum_dict["completions"][1]
        rejected_completion = datum_dict["completions"][0]
    else:
        raise NotImplementedError("Ties are not supported")

    messages_chosen = datum_dict["context"] + chosen_completion["completion"]
    messages_rejected = datum_dict["context"] + rejected_completion["completion"]

    message_log_chosen = get_formatted_message_log(
        messages_chosen, tokenizer, task_data_spec
    )
    message_log_rejected = get_formatted_message_log(
        messages_rejected, tokenizer, task_data_spec
    )

    length_chosen = sum(len(m["token_ids"]) for m in message_log_chosen)
    length_rejected = sum(len(m["token_ids"]) for m in message_log_rejected)

    loss_multiplier = 1.0
    if max(length_chosen, length_rejected) > max_seq_length:
        warnings.warn(
            f"Sequence length {max(length_chosen, length_rejected)} exceeds max_seq_length {max_seq_length}. Ignoring example."
        )
        for message in message_log_chosen:
            message["token_ids"] = message["token_ids"][
                : min(4, max_seq_length // len(message_log_chosen))
            ]
        for message in message_log_rejected:
            message["token_ids"] = message["token_ids"][
                : min(4, max_seq_length // len(message_log_rejected))
            ]
        loss_multiplier = 0.0

    return {
        "message_log_chosen": message_log_chosen,
        "length_chosen": length_chosen,
        "message_log_rejected": message_log_rejected,
        "length_rejected": length_rejected,
        "extra_env_info": None,
        "loss_multiplier": loss_multiplier,
        "idx": idx,
    }


def setup_data(
    tokenizer: AutoTokenizer,
    data_config: DataConfig,
) -> tuple[AllTaskProcessedDataset, dict[str, AllTaskProcessedDataset], TaskDataSpec]:
    """Setup training and validation datasets for DPO."""
    print("\n▶ Setting up DPO data...")

    data = load_preference_dataset(data_config)
    train_dataset = data.formatted_ds["train"]
    val_dataset = data.formatted_ds["validation"]

    print(f"  ✓ Training dataset: {len(train_dataset)} samples")
    if val_dataset:
        print(f"  ✓ Validation dataset: {len(val_dataset)} samples")

    dpo_task_spec = data.task_spec

    train_dataset = AllTaskProcessedDataset(
        train_dataset,
        tokenizer,
        dpo_task_spec,
        dpo_preprocessor,
        max_seq_length=data_config["max_input_seq_length"],
    )

    # Handle multiple validation datasets
    if "val_data_paths" in data_config and data_config["val_data_paths"]:
        val_datasets = {}
        assert isinstance(data_config["val_data_paths"], dict), (
            "val_data_paths must be a dictionary"
        )

        for val_name, val_path in data_config["val_data_paths"].items():
            val_data = PreferenceDataset(val_path)
            print(f"  ✓ Validation '{val_name}': {len(val_data.formatted_ds['train'])} samples")
            val_datasets[val_name] = AllTaskProcessedDataset(
                val_data.formatted_ds["train"],
                tokenizer,
                val_data.task_spec,
                dpo_preprocessor,
                max_seq_length=data_config["max_input_seq_length"],
            )
    else:
        val_datasets = (
            {
                "default": AllTaskProcessedDataset(
                    val_dataset,
                    tokenizer,
                    dpo_task_spec,
                    dpo_preprocessor,
                    max_seq_length=data_config["max_input_seq_length"],
                )
            }
            if val_dataset
            else {}
        )

    return train_dataset, val_datasets, dpo_task_spec


def run_dpo(config: dict[str, Any]) -> None:
    """Run DPO training.

    Args:
        config: Training configuration dictionary.
    """
    print("\n" + "=" * 60)
    print("Starting DPO Training")
    print("=" * 60)

    config: MasterConfig = OmegaConf.to_container(OmegaConf.create(config), resolve=True)

    # Configure backend (dtensor or megatron)
    config = configure_backend(config)

    print("\nFinal config:")
    pprint.pprint(config)

    # Setup log directory
    config["logger"]["log_dir"] = get_next_experiment_dir(config["logger"]["log_dir"])
    print(f"\n📊 Log directory: {config['logger']['log_dir']}")
    if config["checkpointing"]["enabled"]:
        print(f"📊 Checkpoint directory: {config['checkpointing']['checkpoint_dir']}")

    # Initialize Ray
    init_ray()

    # Setup tokenizer
    tokenizer = get_tokenizer(config["policy"]["tokenizer"])

    # Setup data
    train_dataset, val_datasets, dpo_task_spec = setup_data(tokenizer, config["data"])

    # Setup training components
    (
        policy,
        cluster,
        train_dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        dpo_save_state,
        master_config,
    ) = setup(config, tokenizer, train_dataset, val_datasets)

    # Run training
    dpo_train(
        policy,
        train_dataloader,
        val_dataloader,
        tokenizer,
        loss_fn,
        master_config,
        logger,
        checkpointer,
        dpo_save_state,
    )

    print("\n" + "=" * 60)
    print("✅ DPO Training Completed")
    print("=" * 60)
