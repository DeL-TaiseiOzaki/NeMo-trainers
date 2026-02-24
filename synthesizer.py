#!/usr/bin/env python3
"""NeMo Data Synthesizer - Unified Data Synthesis Entry Point.

This script provides a single entry point for synthetic data generation
using NeMo Data Designer with vLLM or remote LLM providers.

Usage:
    uv run synthesizer.py --config configs/synthesis/math_qa_jaen.yaml
    uv run synthesizer.py --config configs/synthesis/math_qa_jaen.yaml --preview

    # With overrides
    uv run synthesizer.py --config configs/synthesis/math_qa_jaen.yaml \
        generation.num_records=5000
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("synthesizer")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="NeMo Data Synthesizer - Unified Data Synthesis Entry Point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run synthesizer.py --config configs/synthesis/math_qa_jaen.yaml
  uv run synthesizer.py --config configs/synthesis/math_qa_jaen.yaml --preview
  uv run synthesizer.py --config configs/synthesis/math_qa_jaen.yaml \\
      generation.num_records=5000
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Run in preview mode (generate small sample)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config without running synthesis",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args, overrides = parser.parse_known_args()
    return args, overrides


def load_config(config_path: str, overrides: list[str]) -> dict[str, Any]:
    """Load and merge configuration."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded configuration from: {config_path}")

    # Apply CLI overrides
    for override in overrides:
        if "=" not in override:
            continue
        key, value = override.split("=", 1)
        keys = key.split(".")
        target = config
        for k in keys[:-1]:
            target = target.setdefault(k, {})

        # Type conversion
        try:
            if value.lower() in ("true", "false"):
                value = value.lower() == "true"
            elif value.lower() == "null":
                value = None
            elif "." in value:
                value = float(value)
            else:
                value = int(value)
        except ValueError:
            pass

        target[keys[-1]] = value
        logger.info(f"  Override: {key} = {value}")

    return config


# =============================================================================
# Provider Setup
# =============================================================================
def setup_providers(providers_config: list[dict[str, Any]]) -> list:
    """Setup model providers from config."""
    from data_designer.essentials import ModelProvider

    providers = []
    for pc in providers_config:
        provider = ModelProvider(
            name=pc["name"],
            endpoint=pc["endpoint"],
            provider_type=pc.get("provider_type", "openai"),
            api_key=pc.get("api_key", "dummy"),
            extra_body=pc.get("extra_body"),
        )
        providers.append(provider)
        logger.info(f"  Provider: {provider.name} -> {provider.endpoint}")

    return providers


# =============================================================================
# Model Setup
# =============================================================================
def setup_models(models_config: list[dict[str, Any]]) -> list:
    """Setup model configurations from config."""
    from data_designer.essentials import ChatCompletionInferenceParams, ModelConfig

    models = []
    for mc in models_config:
        params = mc.get("inference_parameters", {})

        inference_params = ChatCompletionInferenceParams(
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.9),
            max_tokens=params.get("max_tokens", 2048),
        )

        model = ModelConfig(
            alias=mc["alias"],
            model=mc["model"],
            provider=mc["provider"],
            inference_parameters=inference_params,
        )
        models.append(model)
        logger.info(f"  Model: {model.alias} ({model.model})")

    return models


# =============================================================================
# Column Setup
# =============================================================================
def setup_sampler_column(col: dict[str, Any]):
    """Setup a sampler column."""
    from data_designer.essentials import (
        CategorySamplerParams,
        SamplerColumnConfig,
        SamplerType,
    )

    sampler_type_str = col["sampler_type"].upper()
    sampler_type = getattr(SamplerType, sampler_type_str)

    params = None
    if sampler_type == SamplerType.CATEGORY:
        params = CategorySamplerParams(
            values=col["values"],
            weights=col.get("weights"),
        )
    elif sampler_type == SamplerType.UUID:
        from data_designer.essentials import UUIDSamplerParams
        params = UUIDSamplerParams()
    # Add more sampler types as needed

    if params is None:
        raise ValueError(f"Unsupported sampler type: {col['sampler_type']}")

    return SamplerColumnConfig(
        name=col["name"],
        sampler_type=sampler_type,
        params=params,
        drop=col.get("drop", False),
    )


def setup_llm_text_column(col: dict[str, Any]):
    """Setup an LLM text column."""
    from data_designer.essentials import LLMTextColumnConfig

    return LLMTextColumnConfig(
        name=col["name"],
        model_alias=col["model_alias"],
        prompt=col["prompt"],
        drop=col.get("drop", False),
    )


def setup_llm_code_column(col: dict[str, Any]):
    """Setup an LLM code column."""
    from data_designer.essentials import LLMCodeColumnConfig

    return LLMCodeColumnConfig(
        name=col["name"],
        model_alias=col["model_alias"],
        prompt=col["prompt"],
        code_lang=col["code_lang"],
        drop=col.get("drop", False),
    )


def setup_expression_column(col: dict[str, Any]):
    """Setup an expression column."""
    from data_designer.essentials import ExpressionColumnConfig

    return ExpressionColumnConfig(
        name=col["name"],
        template=col["template"],
        drop=col.get("drop", False),
    )


def setup_columns(columns_config: list[dict[str, Any]], config_builder) -> None:
    """Setup all columns from config."""
    column_type_handlers = {
        "sampler": setup_sampler_column,
        "llm_text": setup_llm_text_column,
        "llm_code": setup_llm_code_column,
        "expression": setup_expression_column,
    }

    for col in columns_config:
        col_type = col["type"]
        handler = column_type_handlers.get(col_type)

        if handler is None:
            logger.warning(f"Unsupported column type: {col_type}, skipping {col['name']}")
            continue

        column_config = handler(col)
        config_builder.add_column(column_config)
        logger.debug(f"  Column: {col['name']} ({col_type})")

    logger.info(f"  Configured {len(columns_config)} columns")


# =============================================================================
# Processor Setup
# =============================================================================
def setup_processors(processors_config: list[dict[str, Any]], config_builder) -> None:
    """Setup processors from config."""
    from data_designer.essentials import (
        DropColumnsProcessorConfig,
        SchemaTransformProcessorConfig,
    )

    for proc in processors_config:
        proc_type = proc["type"]

        if proc_type == "drop_columns":
            processor = DropColumnsProcessorConfig(
                name=proc["name"],
                column_names=proc["column_names"],
            )
        elif proc_type == "schema_transform":
            processor = SchemaTransformProcessorConfig(
                name=proc["name"],
                template=proc["template"],
            )
        else:
            logger.warning(f"Unsupported processor type: {proc_type}")
            continue

        config_builder.add_processor(processor)
        logger.info(f"  Processor: {proc['name']} ({proc_type})")


# =============================================================================
# Main Synthesis Logic
# =============================================================================
def run_synthesis(config: dict[str, Any], preview_mode: bool = False) -> None:
    """Run data synthesis."""
    from data_designer.essentials import DataDesigner, DataDesignerConfigBuilder

    print("\n" + "=" * 60)
    print("NeMo Data Synthesizer")
    print("=" * 60)

    # Metadata
    metadata = config.get("metadata", {})
    if metadata:
        print(f"\nProject: {metadata.get('name', 'unnamed')}")
        print(f"Version: {metadata.get('version', '0.0.0')}")

    # Setup providers
    print("\n--- Providers ---")
    providers_config = config.get("providers", [])
    providers = setup_providers(providers_config) if providers_config else []

    # Setup models
    print("\n--- Models ---")
    models_config = config.get("models", [])
    models = setup_models(models_config) if models_config else []

    # Create DataDesigner
    if providers:
        data_designer = DataDesigner(model_providers=providers)
    else:
        data_designer = DataDesigner()

    # Create config builder
    if models:
        config_builder = DataDesignerConfigBuilder(model_configs=models)
    else:
        config_builder = DataDesignerConfigBuilder()

    # Setup columns
    print("\n--- Columns ---")
    setup_columns(config["columns"], config_builder)

    # Setup processors
    processors_config = config.get("processors", [])
    if processors_config:
        print("\n--- Processors ---")
        setup_processors(processors_config, config_builder)

    # Generation settings
    gen_config = config.get("generation", {})
    num_records = gen_config.get("num_records", 1000)
    output_path = gen_config.get("output_path", "data/synthetic/output.jsonl")

    # Reproducibility
    repro_config = config.get("reproducibility", {})
    seed = repro_config.get("seed")

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Run synthesis
    print("\n" + "=" * 60)

    if preview_mode:
        print("Preview Mode - Generating sample records")
        print("=" * 60)

        preview = data_designer.preview(config_builder=config_builder)
        preview.display_sample_record()

    else:
        print(f"Generating {num_records} records")
        print(f"Output: {output_path}")
        print("=" * 60)

        results = data_designer.generate(
            config_builder=config_builder,
            num_records=num_records,
            output_path=output_path,
        )

        print(f"\nGenerated {len(results)} records")
        print(f"Saved to: {output_path}")

        # Save config snapshot
        if repro_config.get("save_config_snapshot", False):
            snapshot_path = repro_config.get(
                "config_snapshot_path",
                str(Path(output_path).parent / "config_snapshot.yaml")
            )
            with open(snapshot_path, "w") as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
            print(f"Config snapshot saved to: {snapshot_path}")

        # Save metrics
        logging_config = config.get("logging", {})
        if logging_config.get("track_metrics", False):
            metrics = {
                "num_records": len(results),
                "output_path": output_path,
                "timestamp": datetime.now().isoformat(),
                "config_version": metadata.get("version", "unknown"),
            }
            metrics_path = logging_config.get(
                "metrics_path",
                str(Path(output_path).parent / "metrics.json")
            )
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            print(f"Metrics saved to: {metrics_path}")

    print("\n" + "=" * 60)
    print("Synthesis Complete")
    print("=" * 60)


def validate_config(config: dict[str, Any]) -> bool:
    """Validate configuration without running synthesis."""
    print("\n--- Config Validation ---")

    errors = []
    warnings = []

    # Check required sections
    if "columns" not in config:
        errors.append("Missing required section: 'columns'")

    # Check providers have required fields
    for i, provider in enumerate(config.get("providers", [])):
        if "name" not in provider:
            errors.append(f"Provider {i}: missing 'name'")
        if "endpoint" not in provider:
            errors.append(f"Provider {i}: missing 'endpoint'")

    # Check models reference valid providers
    provider_names = {p["name"] for p in config.get("providers", [])}
    for model in config.get("models", []):
        if model.get("provider") and model["provider"] not in provider_names:
            # Allow default providers (nvidia, openai)
            if model["provider"] not in ("nvidia", "openai"):
                warnings.append(
                    f"Model '{model.get('alias')}' references "
                    f"undefined provider: {model['provider']}"
                )

    # Check columns reference valid models
    model_aliases = {m["alias"] for m in config.get("models", [])}
    for col in config.get("columns", []):
        if col.get("model_alias") and col["model_alias"] not in model_aliases:
            warnings.append(
                f"Column '{col.get('name')}' references "
                f"undefined model: {col['model_alias']}"
            )

    # Report results
    if errors:
        print("\nErrors:")
        for err in errors:
            print(f"  - {err}")

    if warnings:
        print("\nWarnings:")
        for warn in warnings:
            print(f"  - {warn}")

    if not errors and not warnings:
        print("  Config is valid!")

    return len(errors) == 0


def main() -> int:
    """Main entry point."""
    args, overrides = parse_args()

    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Check config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    try:
        # Load config
        config = load_config(str(config_path), overrides)

        # Dry run - validate only
        if args.dry_run:
            is_valid = validate_config(config)
            return 0 if is_valid else 1

        # Run synthesis
        run_synthesis(config, preview_mode=args.preview)
        return 0

    except KeyboardInterrupt:
        print("\n\nSynthesis interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Synthesis failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
