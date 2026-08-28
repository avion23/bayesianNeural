"""Small command-line shell around the exact Bayesian core."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import prepare_data, read_parquet
from .training import train_model


def _load_config(path: str | None) -> RunConfig:
    if path is None:
        return RunConfig()
    with open(path, "r", encoding="utf-8") as stream:
        return RunConfig.from_dict(json.load(stream))


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def cmd_train(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    market = read_parquet(args.data, exchange=args.exchange, symbol=args.symbol)
    prepared = prepare_data(market, config)
    result = train_model(config, prepared)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output / "checkpoint.pt", result)
    _write_json(output / "summary.json", result.summary())
    _write_json(output / "config.json", config.to_dict())
    _write_json(output / "history.json", list(result.history))
    print(json.dumps(result.summary(), indent=2, sort_keys=True))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    payload = load_checkpoint_payload(args.checkpoint)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    predictor = BayesianPredictor.load(args.checkpoint, args.device)
    market = read_parquet(args.data, exchange=args.exchange, symbol=args.symbol)
    print(json.dumps(predictor.predict_market(market), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exact sampling-free Bayesian neural return forecasting"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--data", required=True)
    train.add_argument("--config")
    train.add_argument("--exchange")
    train.add_argument("--symbol")
    train.add_argument("--output", default="results/latest")
    train.set_defaults(function=cmd_train)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("checkpoint")
    inspect.set_defaults(function=cmd_inspect)

    predict = subparsers.add_parser("predict")
    predict.add_argument("checkpoint")
    predict.add_argument("--data", required=True)
    predict.add_argument("--exchange")
    predict.add_argument("--symbol")
    predict.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    predict.set_defaults(function=cmd_predict)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.function(args))
