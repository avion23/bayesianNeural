"""Command-line interface for analytical NPN-PFP BNN training and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import prepare_data, read_parquet
from .progress import (
    ProgressError,
    ProgressStore,
    build_run_identity,
    canonical_config_identity,
    identity_digest,
    sha256_file,
)
from .training import train_model


def _load_config(path: str | None) -> RunConfig:
    if path is None:
        path = Path(__file__).resolve().parents[1] / "config.canonical_vol_15m.json"
    with open(path, "r", encoding="utf-8") as stream:
        return RunConfig.from_dict(json.load(stream))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def _print_progress(event: dict) -> None:
    print(
        json.dumps(
            {
                key: event[key]
                for key in (
                    "status",
                    "phase",
                    "epoch",
                    "elapsed_seconds",
                    "last_step_seconds",
                    "epoch_duration_seconds",
                    "examples_per_second",
                )
                if key in event
            },
            sort_keys=True,
        ),
        flush=True,
    )


def cmd_train(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    progress = ProgressStore(output)
    raw_sha256 = sha256_file(args.data)
    config_identity = canonical_config_identity(config)
    partial_identity = {
        "config_identity": config_identity,
        "config_sha256": identity_digest(config_identity),
        "data_identity": {
            "raw_data_sha256": raw_sha256,
            "exchange": args.exchange,
            "symbol": args.symbol,
        },
    }
    if args.resume:
        if not progress.manifest_path.exists():
            raise ProgressError(
                "--resume requires progress.json in the output directory"
            )
    else:
        if (output / "checkpoint.pt").exists():
            raise ProgressError(
                "output already contains checkpoint.pt; choose a new output or --resume"
            )
        progress.initialize_pending(partial_identity)
        _print_progress(
            {
                "status": "pending",
                "phase": "prepare",
                "epoch": 0,
                "elapsed_seconds": 0.0,
                "last_step_seconds": 0.0,
                "epoch_duration_seconds": 0.0,
                "examples_per_second": 0.0,
            }
        )
    market = read_parquet(args.data, exchange=args.exchange, symbol=args.symbol)
    prepared = prepare_data(market, config)
    identity = build_run_identity(
        config,
        prepared,
        exchange=args.exchange,
        symbol=args.symbol,
        raw_data_sha256=raw_sha256,
    )
    result = train_model(
        config,
        prepared,
        close=market.close,
        progress=progress,
        resume=args.resume,
        run_identity=identity,
        progress_callback=_print_progress,
    )
    save_checkpoint(output / "checkpoint.pt", result)
    _write_json(output / "summary.json", result.summary())
    _write_json(output / "config.json", config.to_dict())
    _write_json(output / "history.json", list(result.history))
    progress.mark_complete(summary=result.summary())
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
        description="Sampling-free analytical diagonal Gaussian Bitcoin volatility forecasting",
        epilog="Default: config.canonical_vol_15m.json (15-minute BTC volatility). "
        "Use config.canonical_vol.json for the published 9-hour recipe; "
        "see README.md for the residual-recipe API.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--data", required=True)
    train.add_argument(
        "--config",
        help="RunConfig JSON; omitted loads config.canonical_vol_15m.json "
        "(15-minute BTC volatility); config.canonical_vol.json is the published 9-hour recipe",
    )
    train.add_argument("--exchange")
    train.add_argument("--symbol")
    train.add_argument("--output", default="results/latest")
    train.add_argument("--resume", action="store_true")
    train.set_defaults(function=cmd_train)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("checkpoint")
    inspect.set_defaults(function=cmd_inspect)

    predict = subparsers.add_parser("predict")
    predict.add_argument("checkpoint")
    predict.add_argument("--data", required=True)
    predict.add_argument("--exchange")
    predict.add_argument("--symbol")
    predict.add_argument(
        "--device", default="cpu", choices=("auto", "cpu", "cuda", "mps")
    )
    predict.set_defaults(function=cmd_predict)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.function(args))
