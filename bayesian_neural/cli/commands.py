"""Command-line interface for analytical NPN-PFP BNN training, inference, and pricing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..core import BackendName, RunConfig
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
from ..engine.paired_training import forecast_from_predictors
from ..market import MarketSeries, prepare_data, read_parquet
from ..pricing import (
    DecisionPolicy,
    PositionSide,
    PositionSpec,
    ReturnForecast,
    assess_position,
    fair_value,
)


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


def _read_market_series(
    path: str | Path,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
) -> MarketSeries:
    source = Path(path)
    if source.suffix.lower() != ".csv":
        return read_parquet(source, exchange=exchange, symbol=symbol)

    try:
        import polars as pl
    except ImportError as error:
        raise RuntimeError("CSV input requires 'polars'") from error

    frame = pl.read_csv(source, try_parse_dates=True)
    if exchange is not None:
        if "exchange" not in frame.columns:
            raise ValueError("exchange filter requested but column is absent")
        frame = frame.filter(pl.col("exchange") == exchange)
    if symbol is not None:
        if "symbol" not in frame.columns:
            raise ValueError("symbol filter requested but column is absent")
        frame = frame.filter(pl.col("symbol") == symbol)
    if frame.height == 0:
        raise ValueError("market filter produced no rows")
    for identity in ("exchange", "symbol", "timeframe"):
        if identity in frame.columns and frame[identity].n_unique() != 1:
            raise ValueError(f"CSV contains multiple {identity} values")
    timestamp = next(
        (
            name
            for name in ("timestamp_ns", "timestamp", "time", "open_time")
            if name in frame.columns
        ),
        None,
    )
    if timestamp is None:
        raise ValueError("CSV requires timestamp_ns, timestamp, time, or open_time")
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("missing OHLCV columns: " + ", ".join(missing))
    if not frame[timestamp].is_sorted():
        frame = frame.sort(timestamp)
    return MarketSeries.from_mapping(
        {
            timestamp: frame[timestamp].to_numpy(),
            **{name: frame[name].to_numpy() for name in required},
        }
    )


def cmd_train(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    backend: BackendName = args.backend
    if args.resume:
        if backend not in ("auto", "torch"):
            raise ProgressError(
                f"--resume is only supported with --backend torch (got --backend {backend})"
            )
        progress: ProgressStore | None = ProgressStore(output)
        assert progress is not None
        if not progress.manifest_path.exists():
            raise ProgressError("--resume requires progress.json in the output directory")
    else:
        if (output / "checkpoint.pt").exists():
            raise ProgressError(
                "output already contains checkpoint.pt; choose a new output or --resume"
            )
        progress = ProgressStore(output) if backend == "torch" else None

    market = _read_market_series(args.data, exchange=args.exchange, symbol=args.symbol)
    prepared = prepare_data(market, config)

    if progress is not None:
        raw_sha256 = sha256_file(args.data)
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
            backend="torch",
        )
    else:
        result = train_model(
            config,
            prepared,
            close=market.close,
            backend=backend,
        )

    save_checkpoint(output / "checkpoint.pt", result)
    _write_json(output / "summary.json", result.summary())
    _write_json(output / "config.json", config.to_dict())
    _write_json(output / "history.json", list(result.history))
    if progress is not None:
        progress.mark_complete(summary=result.summary())
    print(json.dumps(result.summary(), indent=2, sort_keys=True))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    payload = load_checkpoint_payload(args.checkpoint)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    predictor = BayesianPredictor.load(args.checkpoint, args.device)
    market = _read_market_series(args.data, exchange=args.exchange, symbol=args.symbol)
    print(json.dumps(predictor.predict_market(market), indent=2, sort_keys=True))
    return 0


def cmd_fair_value(args: argparse.Namespace) -> int:
    if args.checkpoint is not None:
        if args.data is None:
            raise ValueError("--data is required when --checkpoint is supplied")
        predictor = BayesianPredictor.load(args.checkpoint, args.device)
        if predictor.config.target_mode != "log_realized_volatility":
            raise ValueError(
                "fair-value --checkpoint must use target_mode='log_realized_volatility'"
            )
        market = _read_market_series(args.data, exchange=args.exchange, symbol=args.symbol)
        pred = predictor.predict_market(market)
        current = float(market.close[-1]) if args.current is None else float(args.current)
        assert pred["predicted_volatility_median"] is not None
        assert pred["log_sigma_std"] is not None
        sigma15 = (
            float(pred["predicted_volatility_median"])
            if args.sigma15 is None
            else float(args.sigma15)
        )
        log_sigma_std = (
            float(pred["log_sigma_std"])
            if args.log_sigma_std is None
            else float(args.log_sigma_std)
        )
    else:
        if args.current is None or args.sigma15 is None:
            raise ValueError(
                "--current and --sigma15 are required unless --checkpoint and --data are supplied"
            )
        current = float(args.current)
        sigma15 = float(args.sigma15)
        log_sigma_std = 0.0 if args.log_sigma_std is None else float(args.log_sigma_std)

    result = fair_value(
        args.strike,
        current,
        args.minutes_left,
        sigma15,
        window_minutes=args.window_minutes,
        log_sigma_std=log_sigma_std,
        market_yes=args.market_yes,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print(f"Probability up: {result['p_up']:.2%}")
    print(f"Fair YES: {result['fair_yes']:.6f} | Fair NO: {result['fair_no']:.6f}")
    if "edge" in result:
        print(f"Edge (fair minus market): {result['edge']:+.6f}")
    return 0


def cmd_position(args: argparse.Namespace) -> int:
    if args.checkpoint is not None and args.checkpoint_flag is not None:
        raise ValueError("specify either positional checkpoint or --checkpoint, not both")
    ckpt_path = args.checkpoint or args.checkpoint_flag

    market: MarketSeries | None = None
    if args.data is not None:
        market = _read_market_series(args.data, exchange=args.exchange, symbol=args.symbol)

    current_price = (
        float(args.current_price)
        if args.current_price is not None
        else (float(market.close[-1]) if market is not None else None)
    )
    if current_price is None:
        raise ValueError("--current-price is required when --data is not provided")
    entry_price = current_price if args.entry_price is None else float(args.entry_price)

    if ckpt_path is not None:
        if market is None:
            raise ValueError("--data is required when assessing a checkpoint")
        primary = BayesianPredictor.load(ckpt_path, args.device)
        if primary.config.target_mode == "horizon_return":
            vol_predictor = (
                BayesianPredictor.load(args.vol_checkpoint, args.device)
                if args.vol_checkpoint is not None
                else None
            )
            horizon = primary.config.horizon if args.horizon is None else int(args.horizon)
            forecast = forecast_from_predictors(primary, vol_predictor, market)
        else:
            if args.vol_checkpoint is not None:
                raise ValueError(
                    "primary checkpoint already uses log_realized_volatility; "
                    "pass a horizon_return primary checkpoint when pairing with --vol-checkpoint"
                )
            if args.mean is None:
                raise ValueError(
                    "log_realized_volatility checkpoint requires --mean "
                    "(or pair with a horizon_return checkpoint)"
                )
            vol_pred = primary.predict_market(market)
            assert vol_pred["predicted_volatility_median"] is not None
            assert vol_pred["log_sigma_std"] is not None
            median_vol = float(vol_pred["predicted_volatility_median"])
            horizon = primary.config.horizon if args.horizon is None else int(args.horizon)
            forecast = ReturnForecast(
                mean=float(args.mean),
                aleatoric_variance=median_vol * median_vol,
                epistemic_variance=(
                    0.0 if args.epistemic_var is None else float(args.epistemic_var)
                ),
                horizon=primary.config.horizon,
                log_sigma_std=float(vol_pred["log_sigma_std"]),
            )
    elif args.vol_checkpoint is not None:
        if market is None or args.mean is None:
            raise ValueError(
                "--vol-checkpoint without a return checkpoint requires --data and --mean"
            )
        vol_predictor = BayesianPredictor.load(args.vol_checkpoint, args.device)
        if vol_predictor.config.target_mode != "log_realized_volatility":
            raise ValueError("--vol-checkpoint must use target_mode='log_realized_volatility'")
        vol_pred = vol_predictor.predict_market(market)
        assert vol_pred["predicted_volatility_median"] is not None
        assert vol_pred["log_sigma_std"] is not None
        median_vol = float(vol_pred["predicted_volatility_median"])
        horizon = vol_predictor.config.horizon if args.horizon is None else int(args.horizon)
        forecast = ReturnForecast(
            mean=float(args.mean),
            aleatoric_variance=median_vol * median_vol,
            epistemic_variance=(0.0 if args.epistemic_var is None else float(args.epistemic_var)),
            horizon=vol_predictor.config.horizon,
            log_sigma_std=float(vol_pred["log_sigma_std"]),
        )
    else:
        if args.mean is None or args.aleatoric_var is None:
            raise ValueError(
                "provide a checkpoint + --data, or explicit --mean and --aleatoric-var"
            )
        horizon = 15 if args.horizon is None else int(args.horizon)
        forecast = ReturnForecast(
            mean=float(args.mean),
            aleatoric_variance=float(args.aleatoric_var),
            epistemic_variance=(0.0 if args.epistemic_var is None else float(args.epistemic_var)),
            horizon=horizon,
            log_sigma_std=(0.0 if args.log_sigma_std is None else float(args.log_sigma_std)),
        )

    position = PositionSpec(
        side=PositionSide[args.side.upper()],
        size=float(args.size),
        entry_price=entry_price,
        current_price=current_price,
        fee_bps=float(args.fee_bps),
        horizon=horizon,
        entry_fee_paid=float(args.entry_fee_paid),
    )
    policy = DecisionPolicy(
        min_edge_prob=float(args.min_edge_prob),
        max_epistemic_share=float(args.max_epistemic_share),
        min_expected_net_pnl=float(args.min_expected_net_pnl),
        kelly_multiplier=float(args.kelly_multiplier),
        max_kelly_fraction=float(args.max_kelly_fraction),
    )
    result = assess_position(position, forecast, policy)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0

    print(f"Signal: {result.signal.value} ({result.reason})")
    print(
        f"Expected net PnL: {result.expected_net_pnl:+.6f} | "
        f"Incremental PnL: {result.expected_incremental_pnl:+.6f}"
    )
    print(
        f"P(profitable): {result.probability_profitable:.2%} | "
        f"P(hold > exit): {result.probability_hold_beats_exit:.2%}"
    )
    print(
        f"Epistemic share: {result.epistemic_variance_share:.2%} | "
        f"Kelly fraction: {result.kelly_fraction:+.4f}"
    )
    print(
        f"PnL intervals: "
        f"50% [{result.pnl_interval_50[0]:+.4f}, {result.pnl_interval_50[1]:+.4f}] | "
        f"80% [{result.pnl_interval_80[0]:+.4f}, {result.pnl_interval_80[1]:+.4f}] | "
        f"95% [{result.pnl_interval_95[0]:+.4f}, {result.pnl_interval_95[1]:+.4f}]"
    )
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
    train.add_argument("--backend", default="auto", choices=("auto", "torch", "mlx", "native"))
    train.set_defaults(function=cmd_train)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("checkpoint")
    inspect.set_defaults(function=cmd_inspect)

    predict = subparsers.add_parser("predict")
    predict.add_argument("checkpoint")
    predict.add_argument("--data", required=True)
    predict.add_argument("--exchange")
    predict.add_argument("--symbol")
    predict.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda", "mps"))
    predict.set_defaults(function=cmd_predict)

    fv = subparsers.add_parser("fair-value")
    fv.add_argument("--strike", type=float, required=True)
    fv.add_argument("--current", type=float)
    fv.add_argument("--minutes-left", type=float, required=True)
    fv.add_argument("--sigma15", type=float)
    fv.add_argument("--window-minutes", type=float, default=15.0)
    fv.add_argument("--log-sigma-std", type=float)
    fv.add_argument("--market-yes", type=float)
    fv.add_argument("--checkpoint")
    fv.add_argument("--data")
    fv.add_argument("--exchange")
    fv.add_argument("--symbol")
    fv.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda", "mps"))
    fv.add_argument("--json", action="store_true")
    fv.set_defaults(function=cmd_fair_value)

    pos = subparsers.add_parser("position")
    pos.add_argument("checkpoint", nargs="?")
    pos.add_argument("--checkpoint", dest="checkpoint_flag")
    pos.add_argument("--vol-checkpoint")
    pos.add_argument("--data")
    pos.add_argument("--exchange")
    pos.add_argument("--symbol")
    pos.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda", "mps"))
    pos.add_argument(
        "--side",
        type=lambda value: value.lower(),
        choices=("long", "short", "flat"),
        default="flat",
    )
    pos.add_argument("--size", type=float, default=1.0)
    pos.add_argument("--entry-price", type=float)
    pos.add_argument("--current-price", type=float)
    pos.add_argument("--fee-bps", type=float, default=0.0)
    pos.add_argument("--horizon", type=int)
    pos.add_argument("--entry-fee-paid", type=float, default=0.0)
    pos.add_argument("--mean", type=float)
    pos.add_argument("--aleatoric-var", type=float)
    pos.add_argument("--epistemic-var", type=float)
    pos.add_argument("--log-sigma-std", type=float)
    pos.add_argument("--min-edge-prob", type=float, default=0.55)
    pos.add_argument("--max-epistemic-share", type=float, default=0.50)
    pos.add_argument("--min-expected-net-pnl", type=float, default=0.0)
    pos.add_argument("--kelly-multiplier", type=float, default=0.25)
    pos.add_argument("--max-kelly-fraction", type=float, default=1.0)
    pos.add_argument("--json", action="store_true")
    pos.set_defaults(function=cmd_position)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.function(args))


__all__ = [
    "build_parser",
    "cmd_fair_value",
    "cmd_inspect",
    "cmd_position",
    "cmd_predict",
    "cmd_train",
    "main",
]
