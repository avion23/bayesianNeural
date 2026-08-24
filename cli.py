#!/usr/bin/env python3
"""Command line entry point for the canonical Bayesian return pipeline."""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.bayesian_last_layer import (
    MODEL_SCHEMA_VERSION,
    MODEL_TYPE,
    supported_activations,
)
from src.training import (
    get_default_config,
    get_preset_config,
    merge_configs,
    run_training,
    validate_config,
)
from src.training.config import PRESETS


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return logging.getLogger("bayesianNeural")


def parse_asset_files(value: str) -> list[str]:
    paths = [Path(item.strip()) for item in value.split(",") if item.strip()]
    if not paths:
        raise ValueError("at least one asset file is required")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("asset files not found: " + ", ".join(missing))
    wrong_format = [str(path) for path in paths if path.suffix.lower() != ".parquet"]
    if wrong_format:
        raise ValueError(
            "production training accepts Parquet only: " + ", ".join(wrong_format)
        )
    return [str(path) for path in paths]


def _parse_thresholds(value: str | None) -> list[float] | None:
    if value is None:
        return None
    thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not thresholds:
        raise ValueError("--threshold-sweep must contain at least one value")
    return thresholds


def _output_directory(root: str, name: str | None) -> Path:
    prefix = name or "training"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(root) / f"{prefix}_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=_json_default)
        stream.write("\n")
    os.replace(temporary, path)


def _write_checkpoint(path: Path, result: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": result["model"].state_dict(),
            "config": result["config"],
            "asset_stats": result["asset_stats"],
            "final_metrics": result["final_metrics"],
        },
        temporary,
    )
    os.replace(temporary, path)


def _training_overrides(args: argparse.Namespace) -> dict:
    mapping = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "hidden_size": args.hidden_size,
        "rho_init": args.rho_init,
        "activation": args.activation,
        "target_mode": args.target_mode,
        "horizon": args.horizon,
        "fee_bps": args.fee_bps,
        "trade_threshold": args.trade_threshold,
        "seed": args.seed,
    }
    overrides = {key: value for key, value in mapping.items() if value is not None}
    thresholds = _parse_thresholds(args.threshold_sweep)
    if thresholds is not None:
        overrides["threshold_sweep"] = thresholds
    if overrides.get("target_mode") == "delayed_reward":
        overrides["allow_discounted_return_target"] = True
    return overrides


def cmd_train(args: argparse.Namespace) -> int:
    logger = setup_logging()
    assets = parse_asset_files(args.assets)
    base = get_preset_config(args.preset) if args.preset else get_default_config()
    config = validate_config(merge_configs(base, _training_overrides(args)))

    logger.info("training %s on %d asset file(s)", MODEL_TYPE, len(assets))
    result = run_training(config, assets, device=args.device)
    output = _output_directory(args.output_dir, args.name)

    _write_checkpoint(output / "checkpoint.pt", result)
    _write_json(output / "config.json", result["config"])
    _write_json(output / "history.json", result["history"])
    _write_json(output / "final_metrics.json", result["final_metrics"])

    metrics = result["final_metrics"]
    logger.info("checkpoint: %s", output / "checkpoint.pt")
    logger.info("validation NLL: %.6f", metrics["val_loss"])
    logger.info("selection score: %.6f", metrics["selection_score"])
    logger.info("fixed-policy net return: %.8f", metrics["strategy_net_return"])
    logger.info("fixed-policy coverage: %.4f", metrics["trade_coverage"])
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    schema = int(config.get("model_schema_version", 1))
    model_type = config.get("model_type", "legacy_full_adf")
    summary = {
        "model_type": model_type,
        "model_schema_version": schema,
        "canonical": model_type == MODEL_TYPE and schema == MODEL_SCHEMA_VERSION,
        "config": config,
        "final_metrics": checkpoint.get("final_metrics", {}),
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sampling-free Bayesian return forecasting"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train the canonical model")
    train.add_argument("--assets", required=True, help="comma-separated Parquet files")
    train.add_argument("--preset", choices=sorted(PRESETS))
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--hidden-size", type=int)
    train.add_argument("--rho-init", type=float)
    train.add_argument("--activation", choices=supported_activations())
    train.add_argument(
        "--target-mode", choices=("delayed_reward", "forward_return")
    )
    train.add_argument("--horizon", type=int)
    train.add_argument("--fee-bps", type=float)
    train.add_argument("--trade-threshold", type=float)
    train.add_argument("--seed", type=int)
    train.add_argument(
        "--threshold-sweep",
        help="comma-separated diagnostic thresholds; never selects checkpoints",
    )
    train.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    train.add_argument("--output-dir", default="results")
    train.add_argument("--name")
    train.set_defaults(function=cmd_train)

    inspect = subparsers.add_parser("inspect", help="print checkpoint metadata")
    inspect.add_argument("checkpoint")
    inspect.set_defaults(function=cmd_inspect)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.function(args))
    except (FileNotFoundError, TypeError, ValueError) as error:
        build_parser().error(str(error))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
