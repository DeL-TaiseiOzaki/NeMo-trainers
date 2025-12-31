#!/usr/bin/env python3
"""SFT (Supervised Fine-Tuning) trainer for NeMo Trainers.

This module wraps NeMo RL's SFT implementation.

Usage:
    from nemo_trainers.sft import run_sft
    run_sft(config)

Backend selection (in config):
    backend: dtensor  # Default, uses FSDP2
    backend: megatron # Uses Megatron-Core
"""

import pprint
from functools import partial
from typing import Any, Callable, Optional

from omegaconf import OmegaConf
from transformers import AutoTokenizer

from nemo_rl.algorithms.sft import MasterConfig, setup, sft_train
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data import DataConfig

from .utils import configure_backend
from nemo_rl.data.datasets import AllTaskProcessedDataset, load_response_dataset
from nemo_rl.data.interfaces import DatumSpec, TaskDataSpec
from nemo_rl.data.llm_message_utils import get_formatted_message_log
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.utils.logger import get_next_experiment_dir


def sft_preprocessor(
    datum_dict: dict[str, Any],
    task_data_spec: TaskDataSpec,
    tokenizer: AutoTokenizer,
    max_seq_length: int,
    idx: int,
    add_bos: bool = True,
    add_eos: bool = True,
    add_generation_prompt: bool = False,
    datum_preprocessor: Optional[Callable] = None,
) -> DatumSpec:
    """Process a datum dictionary for SFT training."""
    if datum_preprocessor is not None:
        datum_dict = datum_preprocessor(datum_dict)

    message_log = get_formatted_message_log(
        datum_dict["messages"],
        tokenizer,
        task_data_spec,
        add_bos_token=add_bos,
        add_eos_token=add_eos,
        add_generation_prompt=add_generation_prompt,
        tools=datum_dict.get("tools", None),
    )

    length = sum(len(m["token_ids"]) for m in message_log)

    loss_multiplier = 1.0
    if length > max_seq_length:
        for message in message_log:
            message["token_ids"] = message["token_ids"][
                : min(4, max_seq_length // len(message_log))
            ]
        loss_multiplier = 0.0

    return {
        "message_log": message_log,
        "length": length,
        "extra_env_info": None,
        "loss_multiplier": loss_multiplier,
        "idx": idx,
    }


def setup_data(
    tokenizer: AutoTokenizer,
    data_config: DataConfig,
    seed: int,
) -> tuple[AllTaskProcessedDataset, Optional[AllTaskProcessedDataset], TaskDataSpec]:
    """Setup training and validation datasets."""
    print("\n▶ Setting up SFT data...")

    data = load_response_dataset(data_config, seed)
    train_dataset = data.formatted_ds["train"]
    val_dataset = data.formatted_ds["validation"]
    sft_task_spec = data.task_spec

    print(
        f"  ✓ Training: {len(train_dataset)} samples, "
        f"Validation: {len(val_dataset) if val_dataset else 0} samples"
    )

    datum_preprocessor = None

    train_dataset = AllTaskProcessedDataset(
        train_dataset,
        tokenizer,
        sft_task_spec,
        partial(
            sft_preprocessor,
            add_bos=data_config["add_bos"],
            add_eos=data_config["add_eos"],
            add_generation_prompt=data_config["add_generation_prompt"],
            datum_preprocessor=datum_preprocessor,
        ),
        max_seq_length=data_config["max_input_seq_length"],
    )

    if val_dataset is not None:
        val_dataset = AllTaskProcessedDataset(
            val_dataset,
            tokenizer,
            sft_task_spec,
            partial(
                sft_preprocessor,
                add_bos=data_config.get("add_bos", True),
                add_eos=data_config.get("add_eos", True),
                add_generation_prompt=data_config["add_generation_prompt"],
                datum_preprocessor=datum_preprocessor,
            ),
            max_seq_length=data_config["max_input_seq_length"],
        )

    return train_dataset, val_dataset, sft_task_spec


def run_sft(config: dict[str, Any]) -> None:
    """Run SFT training.

    Args:
        config: Training configuration dictionary.
    """
    print("\n" + "=" * 60)
    print("Starting SFT Training")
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
    dataset, val_dataset, sft_task_spec = setup_data(
        tokenizer, config["data"], config["sft"]["seed"]
    )

    # Setup training components
    (
        policy,
        cluster,
        train_dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        sft_save_state,
        master_config,
    ) = setup(config, tokenizer, dataset, val_dataset)

    # Run training
    sft_train(
        policy,
        train_dataloader,
        val_dataloader,
        tokenizer,
        loss_fn,
        master_config,
        logger,
        sft_task_spec,
        checkpointer,
        sft_save_state,
    )

    print("\n" + "=" * 60)
    print("✅ SFT Training Completed")
    print("=" * 60)
