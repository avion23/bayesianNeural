"""Command-line interface for analytical NPN-PFP BNN training, inference, and pricing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..core import RunConfig
from ..engine import (
    BayesianPredictor,
    ProgressError,
    ProgressStore,
    build_run_identity,
    load_checkpoint_payload,
    save_checkpoint,
    sha256_file,
    train_model,
)
from ..market import prepare_data, read_parquet
from ..pricing import fair_value


def _load_config(path: str | None) -> RunConfig:
    resolved = (
        Path(__file__).resolve().parents[2] / "config.canonical_vol_15m.json"
        if path is None
        else Path(path)
    )
    with resolved.open("r", encoding="utf-8") as stream:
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


def cmd_fair_value(args: argparse.Namespace) -> int:
    result = fair_value(
        args.strike,
        args.current,
        args.minutes_left,
        args.sigma15,
        log_sigma_std=args.log_sigma_std,
        market_yes=args.market_yes,
    )
    print(f"Probability up: {result['p_up']:.2%}")
    print(f"Fair YES: {result['fair_yes']:.6f} | Fair NO: {result['fair_no']:.6f}")
    if "edge" in result:
        print(f"Edge (fair minus market): {result['edge']:+.6f}")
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

    fv = subparsers.add_parser("fair-value")
    fv.add_argument("--strike", type=float, required=True)
    fv.add_argument("--current", type=float, required=True)
    fv.add_argument("--minutes-left", type=float, required=True)
    fv.add_argument("--sigma15", type=float, required=True)
    fv.add_argument("--log-sigma-std", type=float, default=0.0)
    fv.add_argument("--market-yes", type=float)
    fv.set_defaults(function=cmd_fair_value)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.function(args))


__all__ = [
    "build_parser",
    "cmd_fair_value",
    "cmd_inspect",
    "cmd_predict",
    "cmd_train",
    "main",
]
