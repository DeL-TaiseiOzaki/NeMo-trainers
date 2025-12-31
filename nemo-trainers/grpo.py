#!/usr/bin/env python3
"""GRPO (Group Relative Policy Optimization) trainer for NeMo Trainers.

This module wraps NeMo RL's GRPO implementation for math reasoning tasks.

Usage:
    from nemo_trainers.grpo import run_grpo
    run_grpo(config)

Backend selection (in config):
    backend: dtensor  # Default, uses FSDP2
    backend: megatron # Uses Megatron-Core
"""

import os
import pprint
from collections import defaultdict
from typing import Any, Optional

from omegaconf import OmegaConf
from transformers import PreTrainedTokenizerBase

from nemo_rl.algorithms.grpo import MasterConfig, grpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data import DataConfig

from .utils import configure_backend
from nemo_rl.data.datasets import AllTaskProcessedDataset, load_response_dataset
from nemo_rl.data.interfaces import TaskDataProcessFnCallable, TaskDataSpec
from nemo_rl.data.processors import math_hf_data_processor
from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.environments.math_environment import MathEnvironment
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.utils.logger import get_next_experiment_dir


def setup_data(
    tokenizer: PreTrainedTokenizerBase,
    data_config: DataConfig,
    env_configs: dict[str, Any],
    seed: int,
) -> tuple[
    AllTaskProcessedDataset,
    Optional[AllTaskProcessedDataset],
    dict[str, EnvironmentInterface],
    dict[str, EnvironmentInterface],
]:
    """Setup training data and environment for GRPO."""
    print("\n▶ Setting up GRPO data...")

    math_task_spec = TaskDataSpec(
        task_name="math",
        prompt_file=data_config.get("prompt_file"),
        system_prompt_file=data_config.get("system_prompt_file"),
    )

    # Load dataset
    data: Any = load_response_dataset(data_config, seed)
    task_name = data.task_name if hasattr(data, "task_name") else data.task_spec.task_name

    # Data processor
    task_data_processors: dict[str, tuple[TaskDataSpec, TaskDataProcessFnCallable]] = (
        defaultdict(lambda: (math_task_spec, math_hf_data_processor))
    )
    task_data_processors[task_name] = (math_task_spec, math_hf_data_processor)

    # Setup math environment
    math_env = MathEnvironment.options(
        runtime_env={
            "py_executable": get_actor_python_env(
                "nemo_rl.environments.math_environment.MathEnvironment"
            ),
            "env_vars": dict(os.environ),
        }
    ).remote(env_configs["math"])

    dataset = AllTaskProcessedDataset(
        data.formatted_ds["train"],
        tokenizer,
        math_task_spec,
        task_data_processors,
        max_seq_length=data_config["max_input_seq_length"],
    )

    print(f"  ✓ Training dataset: {len(dataset)} samples")

    val_dataset: Optional[AllTaskProcessedDataset] = None
    if data.formatted_ds["validation"]:
        val_dataset = AllTaskProcessedDataset(
            data.formatted_ds["validation"],
            tokenizer,
            math_task_spec,
            task_data_processors,
            max_seq_length=data_config["max_input_seq_length"],
        )
        print(f"  ✓ Validation dataset: {len(val_dataset)} samples")

    task_to_env: dict[str, EnvironmentInterface] = defaultdict(lambda: math_env)
    task_to_env[task_name] = math_env

    return dataset, val_dataset, task_to_env, task_to_env


def run_grpo(config: dict[str, Any]) -> None:
    """Run GRPO training.

    Args:
        config: Training configuration dictionary.
    """
    print("\n" + "=" * 60)
    print("Starting GRPO Training")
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

    # Configure generation
    assert config["policy"]["generation"] is not None, "Generation config is required for GRPO"
    config["policy"]["generation"] = configure_generation_config(
        config["policy"]["generation"], tokenizer
    )

    # Setup data
    dataset, val_dataset, task_to_env, val_task_to_env = setup_data(
        tokenizer, config["data"], config["env"], config["grpo"]["seed"]
    )

    # Setup training components
    (
        policy,
        policy_generation,
        cluster,
        dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        grpo_state,
        master_config,
    ) = setup(config, tokenizer, dataset, val_dataset)

    # Check if async mode is enabled
    if config["grpo"].get("async_grpo", {}).get("enabled", False):
        from nemo_rl.algorithms.grpo import async_grpo_train

        print("🚀 Running async GRPO training")
        async_config = config["grpo"]["async_grpo"]

        async_grpo_train(
            policy=policy,
            policy_generation=policy_generation,
            dataloader=dataloader,
            val_dataloader=val_dataloader,
            tokenizer=tokenizer,
            loss_fn=loss_fn,
            task_to_env=task_to_env,
            val_task_to_env=val_task_to_env,
            logger=logger,
            checkpointer=checkpointer,
            grpo_save_state=grpo_state,
            master_config=master_config,
            max_trajectory_age_steps=async_config["max_trajectory_age_steps"],
        )
    else:
        print("🚀 Running synchronous GRPO training")

        grpo_train(
            policy,
            policy_generation,
            dataloader,
            val_dataloader,
            tokenizer,
            loss_fn,
            task_to_env,
            val_task_to_env,
            logger,
            checkpointer,
            grpo_state,
            master_config,
        )

    print("\n" + "=" * 60)
    print("✅ GRPO Training Completed")
    print("=" * 60)
