"""Utility functions for NeMo Trainers."""

from typing import Any, Literal

BackendType = Literal["dtensor", "megatron"]


def configure_backend(config: dict[str, Any]) -> dict[str, Any]:
    """Configure backend based on the 'backend' field in config.

    This function ensures consistent backend configuration across all algorithms.
    The backend can be specified at the top level:
        backend: dtensor  # or megatron

    Args:
        config: Configuration dictionary.

    Returns:
        Updated configuration with proper dtensor_cfg/megatron_cfg settings.
    """
    backend = config.get("backend", "dtensor").lower()

    if "policy" not in config:
        return config

    policy = config["policy"]

    if backend == "megatron":
        # Enable Megatron, disable DTensor
        if "megatron_cfg" not in policy:
            policy["megatron_cfg"] = {}
        policy["megatron_cfg"]["enabled"] = True

        if "dtensor_cfg" in policy:
            policy["dtensor_cfg"]["enabled"] = False

        print(f"Backend: Megatron-Core")

    else:  # dtensor (default)
        # Enable DTensor, disable Megatron
        if "dtensor_cfg" not in policy:
            policy["dtensor_cfg"] = {}
        policy["dtensor_cfg"]["enabled"] = True

        if "megatron_cfg" in policy:
            policy["megatron_cfg"]["enabled"] = False

        print(f"Backend: DTensor (FSDP2)")

    return config


def get_backend(config: dict[str, Any]) -> BackendType:
    """Get the backend type from config.

    Args:
        config: Configuration dictionary.

    Returns:
        Backend type: 'dtensor' or 'megatron'.
    """
    return config.get("backend", "dtensor").lower()
