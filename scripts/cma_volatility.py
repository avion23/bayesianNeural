#!/usr/bin/env python3
"""
CMA-ES optimization for volatility prediction BNN.

Searches over: learning_rate, prior_std, rho_init, hidden_size, horizon,
volatility_window, max_beta. Fitness = correlation (higher is better,
negated for CMA-ES minimization).

Uses full dataset with internal 80/20 split for speed.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import sys
import time
import json
import math
import tempfile
import hashlib
from collections import deque

import cma
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_preset_config, validate_config

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CORR_REJECT = 0.3
VAL_LOSS_REJECT = 10.0
CMA_FAILURE_PENALTY = 1e30

# Data subset for fast CMA-ES (use None for full dataset)
DATA_ROWS = 50000  # ~50k rows instead of 150k+

# Parameter search space
PARAM_BOUNDS = {
    "learning_rate": (0.0001, 0.01),
    "prior_std": (0.01, 1.0),
    "rho_init": (-5.0, 1.0),
    "hidden_size": (32, 256),
    "horizon": (5, 120),
    "volatility_window": (10, 120),
    "max_beta": (0.001, 0.1),
}

PARAM_NAMES = list(PARAM_BOUNDS.keys())


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _atomic_json_write(data, filepath, indent=2):
    directory = os.path.dirname(filepath)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(data, f, indent=indent)
        os.replace(tmp_path, filepath)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Config encoding/decoding
# ---------------------------------------------------------------------------

def params_to_config(normalized_params):
    """Build volatility config from normalized [0,1] params."""
    config = get_preset_config("volatility")

    for i, name in enumerate(PARAM_NAMES):
        low, high = PARAM_BOUNDS[name]
        val = low + normalized_params[i] * (high - low)
        if name in ("hidden_size", "horizon", "volatility_window"):
            config[name] = int(round(val))
        else:
            config[name] = float(val)

    # Fixed settings (fast CMA-ES: fewer epochs, smaller batch)
    config["epochs"] = 10
    config["patience"] = 6
    config["min_epochs"] = 6
    config["batch_size"] = 256
    config["num_threads"] = 1
    config["target_mode"] = "volatility"
    config["eb_enabled"] = True
    config["eb_burnin_epochs"] = 3
    config["likelihood"] = "gaussian"
    config["activation"] = "npn"
    config["beta_schedule"] = "cosine"
    config["beta_warmup_epochs"] = 5
    config["num_features"] = 6

    return config


def config_to_params(config):
    """Extract normalized params from config."""
    normalized = []
    for name in PARAM_NAMES:
        low, high = PARAM_BOUNDS[name]
        value = config.get(name, (low + high) / 2)
        normalized.append(np.clip((value - low) / (high - low), 0, 1))
    return np.array(normalized, dtype=float)


# ---------------------------------------------------------------------------
# Single candidate evaluation
# ---------------------------------------------------------------------------

def evaluate_candidate(normalized_params, eval_num=0, seed=42):
    """Evaluate one candidate. Returns fitness dict."""
    config = params_to_config(normalized_params)
    config = validate_config(config)

    # Create temp subset file for fast CMA-ES
    import polars as pl
    full_df = pl.read_parquet("data/processed/btc_training.parquet")
    if DATA_ROWS and len(full_df) > DATA_ROWS:
        subset_df = full_df.tail(DATA_ROWS)
    else:
        subset_df = full_df
    tmp_path = tempfile.mktemp(suffix="_subset.parquet")
    subset_df.write_parquet(tmp_path)

    try:
        torch.manual_seed(seed + eval_num)
        np.random.seed((seed + eval_num) % (2**31))

        results = run_training(
            config,
            asset_files=[tmp_path],
        )

        metrics = results.get("final_metrics", {})
        corr = metrics.get("main_correlation", 0.0)
        val_loss = metrics.get("val_loss", float("inf"))
        dir_acc = metrics.get("directional_accuracy", 0.0)
        kl_div = metrics.get("kl_divergence", 0.0)

        # Rejection gates
        if not math.isfinite(corr) or corr < CORR_REJECT:
            return {
                "fitness": CMA_FAILURE_PENALTY,
                "rejected": True,
                "reject_reason": f"corr={corr:.4f}",
            }
        if not math.isfinite(val_loss) or val_loss > VAL_LOSS_REJECT:
            return {
                "fitness": CMA_FAILURE_PENALTY,
                "rejected": True,
                "reject_reason": f"val_loss={val_loss:.4f}",
            }

        return {
            "fitness": corr,
            "rejected": False,
            "main_correlation": corr,
            "directional_accuracy": dir_acc,
            "val_loss": val_loss,
            "kl_divergence": kl_div,
            "config": {k: v for k, v in config.items() if k in PARAM_NAMES + ["target_mode", "num_features"]},
        }

    except Exception as e:
        return {
            "fitness": CMA_FAILURE_PENALTY,
            "rejected": True,
            "reject_reason": f"error: {type(e).__name__}: {e}",
        }
    finally:
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        # Clear GPU memory between evaluations
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()


# ---------------------------------------------------------------------------
# CMA-ES Optimizer
# ---------------------------------------------------------------------------

class VolatilityCMAOptimizer:

    def __init__(
        self,
        generations=20,
        population=12,
        seed=42,
    ):
        self.generations = generations
        self.population = population
        self.seed = int(seed)

        import logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO, format="%(message)s")

        # Start from volatility preset defaults
        defaults = get_preset_config("volatility")
        self.x0 = config_to_params(defaults)
        self.sigma0 = 0.3

        self.evaluation_count = 0
        self.best_fitness = -float("inf")
        self.best_params = None
        self.best_config = None
        self.best_metrics = None
        self.output_dir = None
        self.results_log = deque(maxlen=250)

    def objective(self, normalized_params):
        """CMA-ES objective (minimize, so negate correlation)."""
        self.evaluation_count += 1

        result = evaluate_candidate(
            normalized_params, self.evaluation_count, self.seed,
        )

        if result["rejected"]:
            self.logger.info(
                f"  Eval {self.evaluation_count:3d}: REJECTED ({result['reject_reason']})"
            )
            return CMA_FAILURE_PENALTY

        # Record result
        entry = {
            "evaluation": self.evaluation_count,
            "fitness": result["fitness"],
            "correlation": result["main_correlation"],
            "directional_accuracy": result["directional_accuracy"],
            "val_loss": result["val_loss"],
            "kl_divergence": result["kl_divergence"],
        }
        self.results_log.append(entry)

        # Track best (fitness is correlation, higher is better)
        if result["fitness"] > self.best_fitness:
            self.best_fitness = result["fitness"]
            self.best_params = normalized_params.copy()
            self.best_config = result["config"]
            self.best_metrics = entry
            self._write_best_checkpoint(entry)
            marker = " *"
        else:
            marker = ""

        self.logger.info(
            f"  Eval {self.evaluation_count:3d}: fitness={result['fitness']:.4f} "
            f"corr={result['main_correlation']:.4f} "
            f"dir={result['directional_accuracy']:.4f} "
            f"val_loss={result['val_loss']:.4f} "
            f"kl={result['kl_divergence']:.0f} | "
            f"lr={result['config']['learning_rate']:.4f} "
            f"prior={result['config']['prior_std']:.3f} "
            f"rho={result['config']['rho_init']:.2f} "
            f"hidden={result['config']['hidden_size']} "
            f"horizon={result['config']['horizon']} "
            f"vw={result['config']['volatility_window']} "
            f"beta={result['config']['max_beta']:.4f}{marker}"
        )

        # CMA-ES minimizes, so negate
        return -result["fitness"]

    def _write_best_checkpoint(self, entry):
        if self.output_dir is None or self.best_params is None:
            return
        checkpoint = {
            "best_fitness": self.best_fitness,
            "best_params": dict(zip(PARAM_NAMES, self.best_params.tolist())),
            "best_config": self.best_config,
            "best_metrics": self.best_metrics,
            "total_evaluations": self.evaluation_count,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _atomic_json_write(
            checkpoint, os.path.join(self.output_dir, "best_checkpoint.json")
        )

    def optimize(self, output_dir="results/cma_volatility"):
        """Run CMA-ES optimization."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.logger.info(f"Starting volatility CMA-ES optimization")
        self.logger.info(f"  Generations: {self.generations}")
        self.logger.info(f"  Population: {self.population}")
        self.logger.info(f"  Parameters: {PARAM_NAMES}")
        self.logger.info(f"  Output: {output_dir}")
        self.logger.info("")

        start_time = time.time()

        es = cma.CMAEvolutionStrategy(
            self.x0,
            self.sigma0,
            {
                "popsize": self.population,
                "bounds": [0, 1],
                "seed": self.seed,
                "verbose": -1,
            },
        )

        gen = 0
        stale = 0
        prev_best = -float("inf")

        while gen < self.generations:
            solutions = es.ask()
            fitnesses = [self.objective(s) for s in solutions]
            es.tell(solutions, fitnesses)

            # Check progress
            current_best = -es.result.fbest
            if current_best > prev_best + 1e-6:
                stale = 0
                prev_best = current_best
            else:
                stale += 1

            gen += 1
            self.logger.info(
                f"  Generation {gen}/{self.generations} complete "
                f"(best fitness: {self.best_fitness:.4f}, stale: {stale})"
            )

            # Early stopping
            if stale >= 5:
                self.logger.info("  Early stopping: 5 generations without improvement")
                break

        elapsed = time.time() - start_time
        self.logger.info("")
        self.logger.info(f"Optimization complete in {elapsed:.1f}s ({elapsed/60:.1f}min)")
        self.logger.info(f"Best fitness: {self.best_fitness:.4f}")
        self.logger.info(f"Best config: {json.dumps(self.best_config, indent=2)}")

        # Save final results
        final = {
            "best_fitness": self.best_fitness,
            "best_params": dict(zip(PARAM_NAMES, self.best_params.tolist())) if self.best_params is not None else None,
            "best_config": self.best_config,
            "best_metrics": self.best_metrics,
            "total_evaluations": self.evaluation_count,
            "generations": gen,
            "elapsed_seconds": elapsed,
            "results_log": _json_safe(list(self.results_log)),
        }
        _atomic_json_write(final, os.path.join(output_dir, "final_results.json"))

        return final


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CMA-ES for volatility BNN")
    parser.add_argument("--generations", type=int, default=20, help="Number of generations")
    parser.add_argument("--population", type=int, default=12, help="Population size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="results/cma_volatility")
    args = parser.parse_args()

    optimizer = VolatilityCMAOptimizer(
        generations=args.generations,
        population=args.population,
        seed=args.seed,
    )
    optimizer.optimize(output_dir=args.output_dir)
