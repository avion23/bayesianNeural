"""Small command-line shell around the analytic Bayesian core."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .checkpoint import load_checkpoint, save_checkpoint
from .config import RunConfig, override_config
from .data import prepare_data, read_parquet
from .training import train_model


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True)


def _load_config(path: str | None) -> RunConfig:
    if path is None:
        return RunConfig()
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("configuration JSON must contain an object")
    return RunConfig.from_dict(value)


def _parse_hidden_sizes(value: str | None) -> list[int] | None:
    if value is None:
        return None
    widths = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not widths:
        raise ValueError("--hidden-sizes must contain at least one width")
    return widths


def _parse_thresholds(value: str | None) -> list[float] | None:
    if value is None:
        return None
    thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not thresholds:
        raise ValueError("--threshold-sweep must contain at least one value")
    return thresholds


def _config_from_args(args: argparse.Namespace) -> RunConfig:
    return override_config(
        _load_config(args.config),
        window_size=args.window_size,
        horizon=args.horizon,
        hidden_sizes=_parse_hidden_sizes(args.hidden_sizes),
        prior_precision_init=args.prior_precision,
        variance_shape_prior=args.variance_shape_prior,
        variance_scale_prior=args.variance_scale_prior,
        evidence_batch_size=args.evidence_batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        fee_bps=args.fee_bps,
        trade_threshold=args.trade_threshold,
        threshold_sweep=_parse_thresholds(args.threshold_sweep),
    )


def _train(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    market = read_parquet(args.asset, exchange=args.exchange, symbol=args.symbol)
    result = train_model(config, prepare_data(market, config))
    save_checkpoint(args.checkpoint, result)
    print(_json(result.summary()))
    return 0


def _inspect(args: argparse.Namespace) -> int:
    checkpoint = load_checkpoint(args.checkpoint)
    print(_json({
        "config": checkpoint.config.to_dict(),
        "expected_interval_ns": checkpoint.expected_interval_ns,
        "summary": checkpoint.metrics,
    }))
    return 0


def _predict(args: argparse.Namespace) -> int:
    checkpoint = load_checkpoint(args.checkpoint, device=args.device)
    market = read_parquet(args.asset, exchange=args.exchange, symbol=args.symbol)
    print(_json(checkpoint.predict(market).to_dict()))
    return 0


def _add_market_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--exchange")
    parser.add_argument("--symbol")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bayesian-neural",
        description="Exact-evidence Bayesian neural-linear return forecasting",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train and write one checkpoint")
    train.add_argument("--asset", required=True, help="one Parquet market stream")
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--config", help="JSON RunConfig")
    train.add_argument("--window-size", type=int)
    train.add_argument("--horizon", type=int)
    train.add_argument("--hidden-sizes", help="comma-separated widths")
    train.add_argument("--prior-precision", type=float)
    train.add_argument("--variance-shape-prior", type=float)
    train.add_argument("--variance-scale-prior", type=float)
    train.add_argument("--evidence-batch-size", type=int)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--epochs", type=int)
    train.add_argument("--seed", type=int)
    train.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    train.add_argument("--fee-bps", type=float)
    train.add_argument("--trade-threshold", type=float)
    train.add_argument(
        "--threshold-sweep",
        help="validation diagnostic only; comma-separated raw-return thresholds",
    )
    _add_market_filters(train)
    train.set_defaults(function=_train)

    inspect = commands.add_parser("inspect", help="print checkpoint metadata")
    inspect.add_argument("checkpoint")
    inspect.set_defaults(function=_inspect)

    predict = commands.add_parser("predict", help="predict from the latest window")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--asset", required=True)
    predict.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    _add_market_filters(predict)
    predict.set_defaults(function=_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
        return 2
