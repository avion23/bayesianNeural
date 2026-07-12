#!/usr/bin/env python3
"""
Clean CLI interface for BNN crypto trading system
"""

import argparse
import json
import os
import sys
import torch
from datetime import datetime

from src.training import (
    run_training,
    get_default_config,
    get_preset_config,
    validate_config,
    merge_configs,
)
from src.training.config import PRESETS
from src.logging_utils import setup_logging
from src.cli_types import optional_positive_int

def parse_asset_files(assets_arg: str) -> list[str]:
    if not assets_arg:
        raise ValueError("No asset files specified")

    files = [f.strip() for f in assets_arg.split(",")]
    missing_files = [f for f in files if not os.path.exists(f)]

    if missing_files:
        raise FileNotFoundError(f"Asset files not found: {missing_files}")

    return [f for f in files if f]  # Filter out empty strings


def setup_output_dir(output_dir: str, experiment_name: str | None = None) -> str:
    if experiment_name:
        dir_name = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        dir_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    full_path = os.path.join(output_dir, dir_name)
    os.makedirs(full_path, exist_ok=True)
    return full_path


def cmd_train(args: argparse.Namespace) -> None:
    logger = setup_logging()

    try:
        asset_files = parse_asset_files(args.assets)
        logger.info(f"Training on assets: {asset_files}")
    except (ValueError, FileNotFoundError) as e:
        logger.error(f"Asset file error: {e}")
        sys.exit(1)

    if args.preset:
        config = get_preset_config(args.preset)
        logger.info(f"Using preset: {args.preset}")
    else:
        config = get_default_config()

    cli_overrides = {}
    if args.epochs:
        cli_overrides["epochs"] = args.epochs
    if args.batch_size:
        cli_overrides["batch_size"] = args.batch_size
    if args.learning_rate:
        cli_overrides["learning_rate"] = args.learning_rate
    if args.hidden_size:
        cli_overrides["hidden_size"] = args.hidden_size
    if args.rho_init is not None:
        cli_overrides["rho_init"] = args.rho_init
    if args.likelihood:
        cli_overrides["likelihood"] = args.likelihood
    if args.activation:
        cli_overrides["activation"] = args.activation
    if args.target_mode:
        cli_overrides["target_mode"] = args.target_mode
        if args.target_mode == "delayed_reward":
            cli_overrides["allow_discounted_return_target"] = True
    if args.horizon:
        cli_overrides["horizon"] = args.horizon
    if args.volatility_window:
        cli_overrides["volatility_window"] = args.volatility_window
    if args.fee_bps is not None:
        cli_overrides["fee_bps"] = args.fee_bps
    if args.trade_threshold is not None:
        cli_overrides["trade_threshold"] = args.trade_threshold
    if args.threshold_sweep:
        cli_overrides["threshold_sweep"] = [
            float(value.strip())
            for value in args.threshold_sweep.split(",")
            if value.strip()
        ]

    config = merge_configs(config, cli_overrides)

    config = validate_config(config)
    output_dir = setup_output_dir(args.output_dir, args.name)
    logger.info(f"Output directory: {output_dir}")

    try:
        result = run_training(config, asset_files, device=args.device)
        logger.info("Training completed successfully")

        model_path = os.path.join(output_dir, "model.pth")
        torch.save({
            'model_state_dict': result['model'].state_dict(),
            'config': result['config'],
            'asset_stats': result['asset_stats'],
            'final_metrics': result['final_metrics']
        }, model_path)
        logger.info(f"Model saved: {model_path}")

        history = result['history']
        best_correlation = max(history['main_correlation']) if history['main_correlation'] else 0.0
        best_fitness = max(history.get('combined_fitness', [])) if history.get('combined_fitness') else best_correlation
        epochs_completed = len(history['train_loss'])

        logger.info(f"\n{'='*60}")
        logger.info(f"TRAINING COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"Duration: {result['duration']:.1f}s ({epochs_completed} epochs)")
        logger.info(f"Output: {output_dir}")
        logger.info(f"")
        logger.info(f"Final Metrics:")
        logger.info(f"  Main Correlation: {result['final_metrics']['main_correlation']:.4f}")
        logger.info(f"  Combined Fitness: {result['final_metrics']['combined_fitness']:.4f}")
        logger.info(f"  Train Loss:       {result['final_metrics']['train_loss']:.4f}")
        logger.info(f"  Val Loss:         {result['final_metrics']['val_loss']:.4f}")
        logger.info(f"  Direction Acc:    {result['final_metrics'].get('directional_accuracy', 0.0):.4f}")
        logger.info(f"  Long/Short Edge:  {result['final_metrics'].get('long_short_edge', 0.0):.4f}")
        logger.info(f"  Net Strategy Ret: {result['final_metrics'].get('strategy_net_return', 0.0):.6f}")
        logger.info(f"  Strategy Thresh:  {result['final_metrics'].get('strategy_threshold', 0.0):.6f}")
        logger.info(f"  Trade Coverage:   {result['final_metrics'].get('trade_coverage', 0.0):.4f}")
        logger.info(f"  KL Divergence:    {result['final_metrics']['kl_divergence']:.4e}")
        logger.info(f"")
        logger.info(f"Best Performance:")
        logger.info(f"  Best Correlation: {best_correlation:.4f}")
        logger.info(f"  Best Fitness:     {best_fitness:.4f}")
        logger.info(f"{'='*60}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


def cmd_optimize(args: argparse.Namespace) -> None:
    logger = setup_logging()

    try:
        asset_files = parse_asset_files(args.assets)
        logger.info(f"Starting CMA-ES optimization with assets: {asset_files}")
    except (ValueError, FileNotFoundError) as e:
        logger.error(f"Asset file error: {e}")
        sys.exit(1)

    from scripts.cma_optimize import run_cma_optimization

    try:
        if args.generations <= 0:
            raise ValueError("--generations must be positive")
        if args.population <= 0:
            raise ValueError("--population must be positive")
        if args.seed < 0:
            raise ValueError("--seed must be non-negative")
        result = run_cma_optimization(
            asset_files=asset_files,
            generations=args.generations,
            population=args.population,
            output_dir=args.output_dir,
            target_mode=args.target_mode,
            activation=args.activation,
            seed=args.seed,
            start_config=args.start_config,
            evaluate_config=args.evaluate_config,
            n_folds=args.n_folds,
            n_seeds=args.n_seeds,
            held_out_frac=args.held_out_frac,
            n_workers=args.n_workers,
            exchange=args.exchange,
            symbol=args.symbol,
            max_rows=args.max_rows,
            candidate_epochs=args.candidate_epochs,
            device=args.device,
            profile=args.profile,
        )

        if args.evaluate_config:
            logger.info("Config evaluation completed successfully")
            logger.info(f"Fitness: {result['fitness']:.4f}")
        elif result.get("performance"):
            performance = result["performance"]
            projected = performance["projected_default_search_seconds"]
            logger.info(
                "CMA throughput %.3f candidates/s; projected default search %s; "
                "objective hash %s",
                performance["candidates_per_second"],
                f"{projected:.1f}s" if projected is not None else "unavailable",
                performance["objective_trace_sha256"],
            )
        else:
            logger.info("CMA-ES optimization completed successfully")
            logger.info(f"Best fitness: {result['best_fitness']:.4f}")
            logger.info(f"Total evaluations: {result['total_evaluations']}")
        logger.info(f"Results saved to: {os.path.abspath(args.output_dir)}")

    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        sys.exit(1)


def cmd_analyze(args: argparse.Namespace) -> None:
    cma_run = getattr(args, 'cma_run', None)
    checkpoint = getattr(args, 'checkpoint', None)
    data = getattr(args, 'data', None)

    if cma_run:
        print(f"CMA convergence dashboard: python scripts/viz_cma_convergence.py --cma-run {cma_run}")
    if checkpoint:
        print(f"Inference tracker: python scripts/viz_tracking.py --checkpoint {checkpoint}")
    if data:
        print(f"  --data {data}")
    if not any([cma_run, checkpoint]):
        print("Usage examples:")
        print("  python scripts/viz_cma_convergence.py --cma-run results/cma_full_data/cma_opt_20260625_102734")
        print("  python scripts/viz_tracking.py --checkpoint path/to/checkpoint.pth --data data/processed/btc_training.parquet")


def main():
    parser = argparse.ArgumentParser(
        description="BNN Crypto Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s train --assets data/btc.csv --epochs 100 --likelihood gaussian
  %(prog)s train --assets data/btc.csv,data/eth.csv --preset research --volatility-window 90
  %(prog)s optimize --assets data/btc.csv --generations 50 --output results/optimized_runs
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    train_parser = subparsers.add_parser("train", help="Run training")
    train_parser.add_argument(
        "--assets", required=True, help="Parquet files (comma-separated)"
    )
    train_parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        help="Configuration preset",
    )
    train_parser.add_argument("--epochs", type=int, help="Number of epochs")
    train_parser.add_argument("--batch-size", type=int, help="Batch size")
    train_parser.add_argument("--learning-rate", type=float, help="Learning rate")
    train_parser.add_argument("--hidden-size", type=int, help="Hidden layer size")
    train_parser.add_argument("--rho-init", type=float, help="Initial posterior rho")
    train_parser.add_argument("--horizon", type=int, help="Prediction horizon in bars")
    train_parser.add_argument(
        "--likelihood",
        choices=["gaussian"],
        help="Two-head compatibility shape used by unified Student-t training",
    )
    train_parser.add_argument(
        "--activation",
        choices=["npn"],
        help="Hidden activation function",
    )
    train_parser.add_argument(
        "--target-mode",
        choices=["delayed_reward", "forward_return"],
        help="Training target construction",
    )
    train_parser.add_argument(
        "--volatility-window",
        type=int,
        help="Window size for input volatility calculation",
    )
    train_parser.add_argument("--fee-bps", type=float, help="Round-trip fee in basis points")
    train_parser.add_argument(
        "--trade-threshold",
        type=float,
        help="Absolute raw-return prediction threshold for trading",
    )
    train_parser.add_argument(
        "--threshold-sweep",
        help="Comma-separated absolute raw-return thresholds to select on validation net return",
    )
    train_parser.add_argument("--device", help="Device (mps/cpu/cuda)")
    train_parser.add_argument(
        "--output-dir", default="results", help="Output directory"
    )
    train_parser.add_argument("--name", help="Experiment name")
    train_parser.set_defaults(func=cmd_train)

    opt_parser = subparsers.add_parser("optimize", help="CMA-ES optimization")
    opt_parser.add_argument(
        "--assets", required=True, help="Parquet files (comma-separated)"
    )
    opt_parser.add_argument(
        "--generations", type=int, default=50, help="CMA-ES generations"
    )
    opt_parser.add_argument(
        "--population", type=int, default=20, help="Population size"
    )
    opt_parser.add_argument(
        "--output-dir", default="results/cma_optimization", help="Output directory"
    )
    opt_parser.add_argument(
        "--target-mode",
        choices=["delayed_reward", "forward_return"],
        default="delayed_reward",
        help="Training target construction",
    )
    opt_parser.add_argument(
        "--activation",
        choices=["npn"],
        default="npn",
        help="Hidden activation function",
    )
    opt_parser.add_argument("--seed", type=int, default=42, help="CMA/training seed")
    opt_parser.add_argument(
        "--start-config",
        help="JSON config/checkpoint to use as CMA initial point",
    )
    opt_parser.add_argument(
        "--evaluate-config",
        help="JSON config/checkpoint to train/evaluate once without CMA",
    )
    opt_parser.add_argument("--n-folds", type=int, default=3)
    opt_parser.add_argument("--n-seeds", type=int, default=1)
    opt_parser.add_argument("--n-workers", type=int, default=1)
    opt_parser.add_argument("--held-out-frac", type=float, default=0.10)
    opt_parser.add_argument("--exchange", default=None)
    opt_parser.add_argument("--symbol", default=None)
    opt_parser.add_argument(
        "--max-rows", type=optional_positive_int, default=150000,
        help="Use the most recent N selected rows; all, none, or 0 uses all rows",
    )
    opt_parser.add_argument("--candidate-epochs", type=int, default=50)
    opt_parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    opt_parser.add_argument("--profile", action="store_true")
    opt_parser.set_defaults(func=cmd_optimize)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze results")
    analyze_parser.add_argument("--cma-run", help="Path to CMA results directory")
    analyze_parser.add_argument("--checkpoint", help="Path to BNN checkpoint .pth file")
    analyze_parser.add_argument("--data", help="Path to BTC data file (.csv or .parquet)")
    analyze_parser.set_defaults(func=cmd_analyze)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
