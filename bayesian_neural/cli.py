"""Small command-line shell around the exact Bayesian core."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import ExampleSplit, prepare_data, read_parquet
from .progress import (
    ProgressError,
    ProgressStore,
    build_run_identity,
    canonical_config_identity,
    identity_digest,
    sha256_file,
)
from .training import train_model
from .tuning import tune_dynamic_hyperparameters


def _load_config(path: str | None) -> RunConfig:
    if path is None:
        return RunConfig()
    with open(path, "r", encoding="utf-8") as stream:
        return RunConfig.from_dict(json.load(stream))


def _write_json(path: Path, value) -> None:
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
    partial_config = canonical_config_identity(config)
    partial_identity = {
        "config_identity": partial_config,
        "config_sha256": identity_digest(partial_config),
        "data_identity": {
            "raw_data_sha256": raw_sha256,
            "exchange": args.exchange,
            "symbol": args.symbol,
        },
    }
    if args.resume:
        if not progress.manifest_path.exists():
            raise ProgressError("--resume requires progress.json in the output directory")
    else:
        if (output / "checkpoint.pt").exists():
            raise ProgressError("output already contains checkpoint.pt; choose a new output or --resume")
        progress.initialize_pending(partial_identity)
        print(
            json.dumps(
                {
                    "status": "pending",
                    "phase": "prepare",
                    "epoch": 0,
                    "elapsed_seconds": 0.0,
                    "last_step_seconds": 0.0,
                    "epoch_duration_seconds": 0.0,
                    "examples_per_second": 0.0,
                    "state_path": progress.state_path.name,
                },
                sort_keys=True,
            ),
            flush=True,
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
        progress=progress,
        resume=args.resume,
        run_identity=identity,
        progress_callback=_print_progress,
    )
    save_checkpoint(output / "checkpoint.pt", result)
    _write_json(output / "summary.json", result.summary())
    _write_json(output / "config.json", config.to_dict())
    _write_json(output / "history.json", list(result.history))
    progress.mark_complete()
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


def _float_list(value: str | None) -> list[float] | None:
    if value is None:
        return None
    try:
        result = [float(item) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError("candidate values must be comma-separated numbers") from error
    if not result:
        raise ValueError("candidate values must not be empty")
    return result


def _slice_tail(split: ExampleSplit, limit: int | None, label: str) -> ExampleSplit:
    """Chronological tail slice: keep the most recent ``limit`` examples.

    ``None`` keeps every example.  Slicing never samples: the kept examples
    are the final ``limit`` rows in time order, and the first kept transition
    step still measures elapsed time since the previous observed example, so
    DynamicState timing stays exact.
    """
    if limit is None:
        return split
    if limit <= 0:
        raise ValueError(f"--max-{label}-examples must be positive")
    if len(split) <= limit:
        return split
    return ExampleSplit(
        split.inputs[-limit:],
        split.targets[-limit:],
        split.start_bar[-limit:],
        split.end_bar[-limit:],
        split.target_end_bar[-limit:],
        split.end_time_ns[-limit:],
        split.transition_steps[-limit:],
    )


def cmd_tune_dynamic(args: argparse.Namespace) -> int:
    destination = Path(args.output).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    if destination == checkpoint_path:
        raise ValueError("--output must not overwrite the input checkpoint path")
    if destination.suffix == ".pt" and destination.exists():
        raise ValueError(
            f"--output would overwrite an existing .pt checkpoint: {destination}"
        )

    predictor = BayesianPredictor.load(args.checkpoint, "cpu")
    market = read_parquet(args.data, exchange=args.exchange, symbol=args.symbol)
    prepared = prepare_data(market, predictor.config)
    if prepared.expected_interval_ns != predictor.expected_interval_ns:
        raise ValueError(
            "tuning data interval "
            f"{prepared.expected_interval_ns} ns does not match the checkpoint "
            f"interval {predictor.expected_interval_ns} ns"
        )
    normalizer = predictor.normalizer
    if prepared.train.inputs.shape[-1] != len(normalizer.feature_center):
        raise ValueError(
            "tuning data feature count "
            f"{prepared.train.inputs.shape[-1]} does not match the checkpoint "
            f"feature contract ({len(normalizer.feature_center)})"
        )
    calibration = _slice_tail(
        prepared.train, args.max_calibration_examples, "calibration"
    )
    validation = _slice_tail(
        prepared.validation, args.max_validation_examples, "validation"
    )

    def normalized(split: ExampleSplit) -> tuple:
        # The checkpoint normalizer defines the model's feature coordinates;
        # never refit a scale on the tuning file.
        return (
            normalizer.normalize_inputs(split.inputs),
            normalizer.normalize_targets(split.targets),
            split.transition_steps,
        )

    def progress(event: dict) -> None:
        print(json.dumps(event, sort_keys=True), flush=True)

    report = tune_dynamic_hyperparameters(
        predictor.model,
        normalized(calibration),
        normalized(validation),
        predictor.config,
        process_std_values=_float_list(args.process_std),
        variance_discount_values=_float_list(args.variance_discount),
        target_scale=normalizer.target_scale,
        progress_callback=progress,
    )
    report["data_slicing"] = {
        "method": "chronological_tail",
        "max_calibration_examples": args.max_calibration_examples,
        "max_validation_examples": args.max_validation_examples,
        "calibration_available": len(prepared.train),
        "calibration_used": len(calibration),
        "validation_available": len(prepared.validation),
        "validation_used": len(validation),
        "input_normalization": "checkpoint",
        "target_scale": normalizer.target_scale,
    }
    _write_json(destination, report)
    print(json.dumps(report, indent=2, sort_keys=True))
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
    predict.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    predict.set_defaults(function=cmd_predict)

    tuning = subparsers.add_parser(
        "tune-dynamic",
        help="diagnostic exact Bayesian process/variance tuning on calibration data",
    )
    tuning.add_argument("checkpoint")
    tuning.add_argument("--data", required=True)
    tuning.add_argument("--exchange")
    tuning.add_argument("--symbol")
    tuning.add_argument("--process-std", help="comma-separated candidates")
    tuning.add_argument("--variance-discount", help="comma-separated candidates")
    tuning.add_argument(
        "--max-calibration-examples",
        type=int,
        default=None,
        help="keep only the most recent N calibration examples (chronological; default: all)",
    )
    tuning.add_argument(
        "--max-validation-examples",
        type=int,
        default=None,
        help="keep only the most recent N validation examples (chronological; default: all)",
    )
    tuning.add_argument("--output", default="dynamic_tuning.json")
    tuning.set_defaults(function=cmd_tune_dynamic)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.function(args))
