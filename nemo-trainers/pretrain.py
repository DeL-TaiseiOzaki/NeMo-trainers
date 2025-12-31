"""Pre-training trainer for NeMo Trainers.

This module provides pre-training functionality using two backends:
- DTensor (NeMo AutoModel): FSDP2-based distributed training
- Megatron (Megatron-Bridge): Megatron-Core based distributed training

Usage:
    uv run trainer.py --config configs/pretrain_llama3_8b.yaml

Backend selection (in config):
    backend: dtensor  # Default, uses NeMo AutoModel (FSDP2)
    backend: megatron # Uses Megatron-Bridge (Megatron-Core)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Add submodules to path
PROJECT_ROOT = Path(__file__).parent.parent
SUBMODULES_PATH = PROJECT_ROOT / "submodules"
NEMO_AUTOMODEL_PATH = SUBMODULES_PATH / "nemo-automodel"
MEGATRON_BRIDGE_PATH = SUBMODULES_PATH / "megatron-bridge" / "src"

if NEMO_AUTOMODEL_PATH.exists():
    sys.path.insert(0, str(NEMO_AUTOMODEL_PATH))
if MEGATRON_BRIDGE_PATH.exists():
    sys.path.insert(0, str(MEGATRON_BRIDGE_PATH))


def run_pretrain(config: dict[str, Any]) -> None:
    """Run pre-training with the specified backend.

    Args:
        config: Configuration dictionary containing:
            - backend: "dtensor" or "megatron"
            - policy: Model configuration
            - data: Data configuration
            - Other training parameters

    Raises:
        ValueError: If backend is not supported.
    """
    # Read backend from top-level config (consistent with SFT/GRPO/DPO)
    backend = config.get("backend", "dtensor").lower()

    print(f"\n{'=' * 60}")
    print(f"Starting Pretrain Training")
    print(f"{'=' * 60}")
    print(f"Backend: {backend.upper()}")

    if backend == "dtensor":
        _run_dtensor_pretrain(config)
    elif backend == "megatron":
        _run_megatron_pretrain(config)
    else:
        raise ValueError(
            f"Unknown pre-training backend: {backend}. "
            "Supported backends: 'dtensor', 'megatron'"
        )


def _run_dtensor_pretrain(config: dict[str, Any]) -> None:
    """Run pre-training using NeMo AutoModel (DTensor/FSDP2).

    Args:
        config: Configuration dictionary.
    """
    from omegaconf import OmegaConf

    from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

    print("Initializing NeMo AutoModel pre-training...")

    # Convert config to OmegaConf for recipe
    automodel_config = _convert_to_automodel_config(config)
    cfg = OmegaConf.create(automodel_config)

    # Create and run recipe
    recipe = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    recipe.setup()
    recipe.run_train_validation_loop()


def _run_megatron_pretrain(config: dict[str, Any]) -> None:
    """Run pre-training using Megatron-Bridge.

    Args:
        config: Configuration dictionary.
    """
    from megatron.bridge.training.config import ConfigContainer
    from megatron.bridge.training.gpt_step import forward_step
    from megatron.bridge.training.pretrain import pretrain

    print("Initializing Megatron-Bridge pre-training...")

    # Get recipe based on model
    model_name = config.get("policy", {}).get("model_name", "")
    recipe_config = _get_megatron_recipe(model_name)

    # Override with user config
    megatron_config = _convert_to_megatron_config(config, recipe_config)

    # Start pre-training
    pretrain(config=megatron_config, forward_step_func=forward_step)


def _convert_to_automodel_config(config: dict[str, Any]) -> dict[str, Any]:
    """Convert trainer config to NeMo AutoModel format.

    Args:
        config: Trainer configuration.

    Returns:
        NeMo AutoModel compatible configuration.
    """
    policy = config.get("policy", {})
    data = config.get("data", {})
    pretrain = config.get("pretrain", {})
    checkpointing = config.get("checkpointing", {})

    # Build AutoModel config
    automodel_cfg = {
        "step_scheduler": {
            "global_batch_size": policy.get("train_global_batch_size", 64),
            "local_batch_size": policy.get("train_micro_batch_size", 1),
            "ckpt_every_steps": checkpointing.get("save_period", 1000),
            "num_epochs": pretrain.get("max_num_epochs", 1),
            "max_steps": pretrain.get("max_num_steps", 10000),
        },
        "dist_env": {
            "backend": "nccl",
            "timeout_minutes": 30,
        },
        "model": {
            "_target_": "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained",
            "pretrained_model_name_or_path": policy.get("model_name", ""),
        },
        "dataset": _build_automodel_dataset_config(data),
        "dataloader": {
            "_target_": "torchdata.stateful_dataloader.StatefulDataLoader",
            "shuffle": data.get("shuffle", True),
            "collate_fn": "nemo_automodel.components.datasets.utils.default_collater",
        },
        "loss_fn": {
            "_target_": "nemo_automodel.components.loss.masked_ce.MaskedCrossEntropy",
        },
        "optimizer": _build_optimizer_config(policy.get("optimizer", {})),
        "distributed": _build_distributed_config(policy.get("dtensor_cfg", {})),
    }

    return automodel_cfg


def _build_automodel_dataset_config(data_config: dict[str, Any]) -> dict[str, Any]:
    """Build dataset config for AutoModel.

    Args:
        data_config: Data configuration from trainer config.

    Returns:
        AutoModel dataset configuration.
    """
    dataset_path = data_config.get("dataset_path", "")

    # Check if it's a binary shard (NanoGPT style) or HF dataset
    if dataset_path.endswith(".bin") or "*" in dataset_path:
        return {
            "_target_": "nemo_automodel.components.datasets.llm.nanogpt_dataset.NanogptDataset",
            "file_pattern": dataset_path,
            "seq_len": data_config.get("max_input_seq_length", 2048),
            "shuffle_files": data_config.get("shuffle", True),
        }
    else:
        # HF-style dataset
        return {
            "_target_": "nemo_automodel.components.datasets.llm.hf_dataset.HFDataset",
            "dataset_path": dataset_path,
            "max_seq_length": data_config.get("max_input_seq_length", 2048),
        }


def _build_optimizer_config(optimizer_config: dict[str, Any]) -> dict[str, Any]:
    """Build optimizer config for AutoModel.

    Args:
        optimizer_config: Optimizer configuration from trainer config.

    Returns:
        AutoModel optimizer configuration.
    """
    kwargs = optimizer_config.get("kwargs", {})
    return {
        "_target_": optimizer_config.get("name", "torch.optim.AdamW"),
        "lr": kwargs.get("lr", 1e-4),
        "betas": kwargs.get("betas", [0.9, 0.95]),
        "weight_decay": kwargs.get("weight_decay", 0.1),
    }


def _build_distributed_config(dtensor_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build distributed config for AutoModel.

    Args:
        dtensor_cfg: DTensor configuration from trainer config.

    Returns:
        AutoModel distributed configuration.
    """
    return {
        "_target_": "nemo_automodel.components.distributed.fsdp2.FSDP2Manager",
        "dp_size": None,
        "tp_size": dtensor_cfg.get("tensor_parallel_size", 1),
        "cp_size": dtensor_cfg.get("context_parallel_size", 1),
        "sequence_parallel": dtensor_cfg.get("sequence_parallel", False),
    }


def _get_megatron_recipe(model_name: str) -> Any:
    """Get Megatron recipe config based on model name.

    Args:
        model_name: HuggingFace model name.

    Returns:
        Megatron recipe configuration.
    """
    model_lower = model_name.lower()

    # Import appropriate recipe
    if "llama" in model_lower:
        if "70b" in model_lower:
            from megatron.bridge.recipes.llama import llama31_70b_pretrain_config
            return llama31_70b_pretrain_config()
        elif "8b" in model_lower:
            from megatron.bridge.recipes.llama import llama31_8b_pretrain_config
            return llama31_8b_pretrain_config()
        else:
            from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
            return llama32_1b_pretrain_config()
    elif "qwen" in model_lower:
        from megatron.bridge.recipes.qwen import qwen25_7b_pretrain_config
        return qwen25_7b_pretrain_config()
    else:
        # Default to Llama 3.2 1B
        from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
        return llama32_1b_pretrain_config()


def _convert_to_megatron_config(
    config: dict[str, Any],
    recipe_config: Any,
) -> Any:
    """Convert trainer config to Megatron-Bridge format.

    Args:
        config: Trainer configuration.
        recipe_config: Base recipe configuration.

    Returns:
        Megatron-Bridge compatible configuration.
    """
    from megatron.bridge.training.utils.omegaconf_utils import process_config_with_overrides
    from omegaconf import OmegaConf

    policy = config.get("policy", {})
    data = config.get("data", {})
    pretrain = config.get("pretrain", {})
    checkpointing = config.get("checkpointing", {})
    logger_config = config.get("logger", {})
    cluster = config.get("cluster", {})

    # Build overrides
    overrides = []

    # Training settings
    if "max_num_steps" in pretrain:
        overrides.append(f"train.train_iters={pretrain['max_num_steps']}")
    if "train_global_batch_size" in policy:
        overrides.append(f"train.global_batch_size={policy['train_global_batch_size']}")
    if "train_micro_batch_size" in policy:
        overrides.append(f"train.micro_batch_size={policy['train_micro_batch_size']}")

    # Model settings
    if "max_total_sequence_length" in policy:
        overrides.append(f"model.seq_length={policy['max_total_sequence_length']}")
        overrides.append(f"dataset.sequence_length={policy['max_total_sequence_length']}")

    dtensor_cfg = policy.get("dtensor_cfg", {})
    if "tensor_parallel_size" in dtensor_cfg:
        overrides.append(f"model.tensor_model_parallel_size={dtensor_cfg['tensor_parallel_size']}")
    if "context_parallel_size" in dtensor_cfg:
        overrides.append(f"model.context_parallel_size={dtensor_cfg['context_parallel_size']}")

    # Optimizer settings
    optimizer = policy.get("optimizer", {}).get("kwargs", {})
    if "lr" in optimizer:
        overrides.append(f"optimizer.lr={optimizer['lr']}")
    if "weight_decay" in optimizer:
        overrides.append(f"optimizer.weight_decay={optimizer['weight_decay']}")

    # Checkpoint settings
    if "checkpoint_dir" in checkpointing:
        overrides.append(f"checkpoint.save={checkpointing['checkpoint_dir']}")
        overrides.append(f"checkpoint.load={checkpointing['checkpoint_dir']}")
    if "save_period" in checkpointing:
        overrides.append(f"checkpoint.save_interval={checkpointing['save_period']}")

    # Logger settings
    if "log_dir" in logger_config:
        overrides.append(f"logger.tensorboard_dir={logger_config['log_dir']}")
    if logger_config.get("wandb_enabled"):
        wandb = logger_config.get("wandb", {})
        if "project" in wandb:
            overrides.append(f"logger.wandb_project={wandb['project']}")

    # Apply overrides to recipe config
    if overrides:
        return process_config_with_overrides(
            recipe_config,
            cli_overrides=overrides,
        )

    return recipe_config
