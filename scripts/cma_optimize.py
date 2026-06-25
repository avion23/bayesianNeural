#!/usr/bin/env python3
"""
CMA-ES optimization for BNN hyperparameters.
Walk-forward CV, rejection gates, fold variance penalty.
"""

import os
import pickle
import tempfile

# Prevent cma/BLAS from corrupting PyTorch's BLAS state on macOS ARM.
# Must be set before any BLAS-linked library is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import sys
import time
import json
import math
from collections import deque
import cma
import numpy as np
import torch
import polars as pl

# Single-threaded BLAS avoids the OMP pthread_mutex_init failures observed
# when CMA's BLAS and PyTorch's BLAS both try to spawn thread pools inside
# the same process. Per-fold training also sets num_threads=1 explicitly.
torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_default_config, validate_config, merge_configs
from src.training.core import score_metrics
from src.preprocessing import BitcoinPreprocessor
from src.batch_loader import TensorBatchLoader

# Walk-forward CV
N_FOLDS = 3
FOLD_STD_PENALTY = 0.3

# Rejection gates -- configs worse than these are hard-rejected
DIR_ACC_REJECT = 0.45
VAL_LOSS_REJECT = 10.0
FITNESS_WORST = -10.0

CMA_FAILURE_PENALTY = 1e30


class CMAOptimizer:

    def __init__(
        self,
        asset_files,
        generations=50,
        population=40,
        target_mode="delayed_reward",
        activation="leaky_relu",
        seed=42,
        start_config=None,
        n_folds=N_FOLDS,
        n_seeds=1,
    ):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population
        self.target_mode = target_mode
        self.activation = activation
        self.seed = int(seed)
        self.n_folds = n_folds
        self.n_seeds = n_seeds
        self.start_config = (
            self._read_config_file(start_config) if start_config else None
        )

        import logging

        self.logger = logging.getLogger("bnn_trader.cma")
        logging.basicConfig(level=logging.INFO, format="%(message)s")

        if target_mode == "forward_return":
            self.param_bounds = {
                "learning_rate": (0.0001, 0.01),
                "gamma": (0.99, 1.0),
                "horizon": (5, 120),
                "hidden_size": (32, 256),
                "prior_std": (0.05, 3.0),
                "rho_init": (-5.0, 1.0),
                "window_size": (20, 240),
            }
        else:
            self.param_bounds = {
                "learning_rate": (0.0001, 0.01),
                "gamma": (0.5, 1.0),  # Wide range: low gamma focuses on near-term
                "horizon": (5, 500),   # Reduced: low gamma makes long horizons irrelevant
                "hidden_size": (32, 512),
                "prior_std": (0.05, 3.0),
                "rho_init": (-5.0, 1.0),
                "window_size": (20, 500),
            }

        self.param_names = list(self.param_bounds.keys())

        self.x0 = self._get_initial_params()
        self.sigma0 = 0.3

        self.evaluation_count = 0
        self.best_fitness = -float("inf")
        self.best_params = None
        self.best_config = None
        self.best_metrics = None
        self.best_entry = None
        self.output_dir = None
        self.results_log = deque(maxlen=100000)

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.preloaded_data = self._preload_data()
        self.scaler = (
            torch.cuda.amp.GradScaler() if self.device.type == "cuda" else None
        )

    @staticmethod
    def _read_config_file(path):
        with open(path) as f:
            data = json.load(f)
        for key in ("best_config", "best_parameters", "config"):
            if isinstance(data, dict) and isinstance(data.get(key), dict):
                return data[key]
        if isinstance(data, dict):
            return data
        raise ValueError(f"Config file must contain a JSON object: {path}")

    def _get_initial_params(self):
        if self.start_config:
            best_params = self.start_config
        elif self.target_mode == "forward_return":
            best_params = {
                "learning_rate": 0.001,
                "gamma": 1.0,
                "horizon": 200,
                "hidden_size": 128,
                "prior_std": 0.1,
                "rho_init": -3.0,
                "window_size": 120,
            }
        else:
            best_params = {
                "learning_rate": 0.001,
                "gamma": 0.95,  # Focus on near-term returns
                "horizon": 50,   # Shorter horizon with discounting
                "hidden_size": 128,
                "prior_std": 0.1,
                "rho_init": -3.0,
                "window_size": 120,
            }

        x0 = []
        for param in self.param_names:
            current_val = best_params.get(
                param,
                (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2,
            )
            low, high = self.param_bounds[param]
            normalized = (current_val - low) / (high - low)
            x0.append(np.clip(normalized, 0, 1))

        return x0

    def _set_eval_seed(self):
        eval_seed = self.seed + self.evaluation_count
        np.random.seed(eval_seed)
        torch.manual_seed(eval_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(eval_seed)

    def _preload_data(self):
        data = {}
        self.logger.info("Pre-loading all asset data...")
        for i, asset_file in enumerate(self.asset_files):
            asset_name = f"asset_{i}"
            if asset_file.endswith(".parquet"):
                df = pl.read_parquet(asset_file)
            else:
                df = pl.read_csv(asset_file)
            pass  # use all rows
            data[asset_name] = df
        self.logger.info("Data pre-loading complete.")
        return data

    # ------------------------------------------------------------------ #
    # Walk-forward fold builder
    # ------------------------------------------------------------------ #

    def _build_wf_folds(self, config):
        """Build n_folds CV folds + 1 held-out test fold.

        Returns list of (train_loader, val_loader, asset_stats) tuples.
        Each fold normalizes on its own train stats only (no leakage).
        """
        from src.data_preparation import create_windows_from_features

        gap = config["horizon"] + config["window_size"] + 100
        min_len = min(len(df) for df in self.preloaded_data.values())

        n_blocks = self.n_folds + 2
        block = max(1, min_len // n_blocks)

        folds = []
        for i in range(self.n_folds):
            train_end = block * (i + 1)
            val_start = train_end + gap
            val_end = min(train_end + block, min_len)
            if val_start >= val_end:
                continue
            fold = self._make_fold_from_slices(
                config, 0, train_end, val_start, val_end
            )
            if fold is not None:
                folds.append(fold)

        # Held-out test fold: trained on everything before it
        train_all_end = block * (self.n_folds + 1)
        test_start = train_all_end + gap
        test_end = min_len
        if test_start < test_end:
            test_fold = self._make_fold_from_slices(
                config, 0, train_all_end, test_start, test_end
            )
            if test_fold is not None:
                folds.append(test_fold)

        return folds

    def _make_fold_from_slices(
        self, config, train_start, train_end, val_start, val_end
    ):
        """Build one fold from temporal slices of preloaded DataFrames."""
        from src.data_preparation import create_windows_from_features

        all_train_x, all_train_y = [], []
        all_val_x, all_val_y = [], []
        all_val_target_medians, all_val_target_iqrs = [], []
        asset_stats = {}

        for asset_name, df in self.preloaded_data.items():
            n = len(df)
            # Clamp to actual data length
            te = min(train_end, n)
            vs = min(val_start, n)
            ve = min(val_end, n)
            if te <= train_start or ve <= vs:
                continue

            train_df = df.slice(train_start, te - train_start)
            val_df = df.slice(vs, ve - vs)

            if len(train_df) == 0 or len(val_df) == 0:
                continue

            preprocessor = BitcoinPreprocessor(
                gamma=config["gamma"],
                horizon=config["horizon"],
                target_mode=config.get("target_mode", "delayed_reward"),
            )
            preprocessor.fit_normalization_stats(train_df, config["window_size"])

            asset_stats[asset_name] = {
                "input_stats": preprocessor.input_stats,
                "target_stats": preprocessor.target_stats,
            }

            train_x, train_y = preprocessor.preprocess_for_training(
                train_df, config["window_size"], fit_stats=False
            )
            val_x, val_y = preprocessor.preprocess_for_training(
                val_df, config["window_size"], fit_stats=False
            )

            if len(train_x) > 0:
                win_x, win_y = create_windows_from_features(
                    train_x, train_y, config["window_size"], stride=8
                )
                if len(win_x) > 0:
                    all_train_x.append(win_x)
                    all_train_y.append(win_y)

            if len(val_x) > 0:
                win_x, win_y = create_windows_from_features(
                    val_x, val_y, config["window_size"], stride=10
                )
                if len(win_x) > 0:
                    all_val_x.append(win_x)
                    all_val_y.append(win_y)
                    target_median, target_iqr = preprocessor.target_stats
                    all_val_target_medians.append(
                        np.full(len(win_y), target_median, dtype=np.float32)
                    )
                    all_val_target_iqrs.append(
                        np.full(len(win_y), target_iqr, dtype=np.float32)
                    )

        if not all_train_x or not all_val_x:
            return None

        train_x = np.concatenate(all_train_x, axis=0)
        train_y = np.concatenate(all_train_y, axis=0)
        val_x = np.concatenate(all_val_x, axis=0)
        val_y = np.concatenate(all_val_y, axis=0)
        val_target_medians = np.concatenate(all_val_target_medians, axis=0)
        val_target_iqrs = np.concatenate(all_val_target_iqrs, axis=0)

        asset_stats["_val_target_medians"] = torch.from_numpy(
            val_target_medians
        ).float()
        asset_stats["_val_target_iqrs"] = torch.from_numpy(val_target_iqrs).float()

        # Flatten 3D windows (N, W, F) to 2D (N, W*F) for TensorBatchLoader
        # Pass as numpy arrays so shuffling happens at numpy level
        # (avoids torch fancy-indexing segfaults from cma BLAS conflict)
        train_N, train_W, train_F = train_x.shape
        val_N, val_W, val_F = val_x.shape
        asset_stats["_window_shape"] = (train_W, train_F)

        bs = config["batch_size"]
        train_loader = TensorBatchLoader(
            train_x.reshape(train_N, train_W * train_F).astype(np.float32),
            train_y.astype(np.float32),
            batch_size=bs,
            shuffle=True,
        )
        val_loader = TensorBatchLoader(
            val_x.reshape(val_N, val_W * val_F).astype(np.float32),
            val_y.astype(np.float32),
            batch_size=bs,
            shuffle=False,
        )

        return train_loader, val_loader, asset_stats

    # ------------------------------------------------------------------ #
    # Rejection gates
    # ------------------------------------------------------------------ #

    def _metrics_rejected(self, metrics):
        """Return (rejected, reason) for clearly-bad configs."""
        da = metrics.get("directional_accuracy", 0.0)
        vl = metrics.get("val_loss", float("inf"))
        nr = metrics.get("strategy_net_return", float("nan"))

        if not math.isfinite(da) or da < DIR_ACC_REJECT:
            return True, f"dir_acc={da:.4f}"
        if not math.isfinite(vl) or vl > VAL_LOSS_REJECT:
            return True, f"val_loss={vl:.4g}"
        if not math.isfinite(nr):
            return True, f"net_return={nr}"
        return False, ""

    # ------------------------------------------------------------------ #
    # Reshape wrapper: 2D flattened windows back to 3D for the model
    # ------------------------------------------------------------------ #

    class _Reshape3DLoader:
        """Wraps a TensorBatchLoader, reshaping 2D (N, W*F) back to 3D (N, W, F)."""

        def __init__(self, loader, window_size, num_features):
            self._loader = loader
            self._ws = window_size
            self._nf = num_features
            self.dataset = loader.dataset

        def __len__(self):
            return len(self._loader)

        def __iter__(self):
            for tensors in self._loader:
                x, y = tensors[0], tensors[1]
                yield x.reshape(-1, self._ws, self._nf), y

    # ------------------------------------------------------------------ #
    # Single-fold training (uses TensorBatchLoader)
    # ------------------------------------------------------------------ #

    def _train_on_fold(self, config, train_loader, val_loader, asset_stats):
        """Train on one fold and return metrics dict."""
        # Force single-threaded BLAS for the duration of this fold. CMA's
        # objective runs sequentially in one process, so multiple BLAS thread
        # pools only contend and trigger OMP pthread_mutex_init failures.
        # Save/restore so process-global state isn't leaked across folds.
        saved_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return self._train_on_fold_impl(
                config, train_loader, val_loader, asset_stats
            )
        finally:
            torch.set_num_threads(saved_threads)

    def _train_on_fold_impl(self, config, train_loader, val_loader, asset_stats):
        from src.models import BNN
        from src.training.core import _batch_train_step, evaluate_model
        from src.utils import beta_schedule

        num_features = config.get("num_features", 5)
        model = BNN(
            window_size=config["window_size"],
            bnn_sizes=[
                config["hidden_size"],
                config["hidden_size"] // 2,
                (2 if config["likelihood"] == "gaussian" else 1),
            ],
            prior_std=config["prior_std"],
            likelihood=config["likelihood"],
            num_features=num_features,
            activation=config.get("activation", "leaky_relu"),
            rho_init=config.get("rho_init", -3.0),
        ).to(self.device)

        mu_params = [p for n, p in model.named_parameters() if "mu" in n]
        rho_params = [p for n, p in model.named_parameters() if "rho" in n and "mu" not in n]
        other_params = [
            p
            for n, p in model.named_parameters()
            if "mu" not in n and "rho" not in n
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": mu_params, "weight_decay": 0.01},
                {"params": rho_params, "weight_decay": 0.0},  # rho must stay free; KL handles regularization
                {"params": other_params, "weight_decay": 0.01},
            ],
            lr=config["learning_rate"],
        )
        grad_clip = config.get("grad_clip")
        rho_grad_clip = config.get("rho_grad_clip")

        best_fitness = -float("inf")
        best_val_metrics = None
        best_train_loss = None
        plateau_counter = 0
        last_vm = None

        ws = config["window_size"]
        nf = config.get("num_features", 5)
        val_loader_3d = self._Reshape3DLoader(val_loader, ws, nf)
        eval_interval = config.get("eval_interval", 1)

        for epoch in range(config["epochs"]):
            model.train()

            beta_warmup_epochs = config.get("beta_warmup_epochs", 20)
            warmup_ratio = (
                beta_warmup_epochs / config["epochs"]
                if config["epochs"] > 0
                else 0.0
            )

            beta = beta_schedule(
                epoch,
                config["epochs"],
                len(train_loader.dataset),
                by="epoch",
                schedule_type=config["beta_schedule"],
                warmup_ratio=warmup_ratio,
                max_beta=1.0,
            )

            epoch_train_losses = []
            for x_price, target in train_loader:
                x_price = x_price.reshape(-1, ws, nf).to(self.device)
                target = target.to(self.device)
                loss_tensor = _batch_train_step(
                    model,
                    optimizer,
                    x_price,
                    target,
                    len(train_loader.dataset),
                    beta,
                    scaler=self.scaler,
                    rho_params=rho_params,
                    rho_grad_clip=rho_grad_clip,
                    grad_clip=grad_clip,
                )
                epoch_train_losses.append(loss_tensor)

            # Eval at eval_interval cadence and always on last epoch
            is_last = epoch == config["epochs"] - 1
            should_eval = (epoch % eval_interval == 0) or is_last

            if should_eval:
                val_metrics = evaluate_model(
                    model, val_loader_3d, self.device, asset_stats, config
                )
                last_vm = val_metrics
            else:
                val_metrics = last_vm

            if val_metrics is not None:
                current_fitness = score_metrics(val_metrics, config.get("target_mode"))
                if current_fitness > best_fitness:
                    best_fitness = current_fitness
                    best_val_metrics = val_metrics.copy()
                    best_train_loss = (
                        torch.stack(epoch_train_losses).mean().item()
                        if epoch_train_losses
                        else 0.0
                    )
                    plateau_counter = 0
                else:
                    plateau_counter += 1

            patience = config.get("patience", 30)
            if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
                break

        final_val_metrics = (
            best_val_metrics if best_val_metrics is not None else last_vm
        )
        metrics = {
            "train_loss": (
                best_train_loss
                if best_train_loss is not None
                else (
                    torch.stack(epoch_train_losses).mean().item()
                    if epoch_train_losses
                    else 0.0
                )
            ),
            "val_loss": final_val_metrics["val_loss"],
            "main_correlation": final_val_metrics["main_correlation"],
            "combined_fitness": best_fitness,
            "kl_divergence": 0.0,
            "directional_accuracy": final_val_metrics.get(
                "directional_accuracy", 0.0
            ),
            "long_short_edge": final_val_metrics.get("long_short_edge", 0.0),
            "strategy_gross_return": final_val_metrics.get(
                "strategy_gross_return", 0.0
            ),
            "strategy_fee_return": final_val_metrics.get(
                "strategy_fee_return", 0.0
            ),
            "strategy_net_return": final_val_metrics.get(
                "strategy_net_return", 0.0
            ),
            "strategy_turnover": final_val_metrics.get("strategy_turnover", 0.0),
            "trade_coverage": final_val_metrics.get("trade_coverage", 0.0),
            "strategy_threshold": final_val_metrics.get("strategy_threshold", 0.0),
            "active_directional_accuracy": final_val_metrics.get(
                "active_directional_accuracy", 0.0
            ),
            "active_trade_count": final_val_metrics.get("active_trade_count", 0),
            "threshold_sweep": final_val_metrics.get("threshold_sweep", []),
            "avg_posterior_std": model.posterior_width_diagnostics(),
        }

        del model, optimizer
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return metrics

    # ------------------------------------------------------------------ #
    # Legacy single-split path (used by evaluate_config)
    # ------------------------------------------------------------------ #

    def _prepare_tensors_from_preloaded(self, config):
        from src.data_preparation import prepare_tensors
        from torch.utils.data import TensorDataset

        train_tensors, val_tensors, asset_stats = prepare_tensors(
            preloaded_data=self.preloaded_data, config=config
        )
        train_dataset = TensorDataset(train_tensors[0], train_tensors[1])
        val_dataset = TensorDataset(val_tensors[0], val_tensors[1])

        return train_dataset, val_dataset, asset_stats

    def _run_lightweight_training(
        self, config, train_dataset, val_dataset, asset_stats
    ):
        from torch.utils.data import DataLoader

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=0,
        )
        return self._train_on_fold(config, train_loader, val_loader, asset_stats)

    # ------------------------------------------------------------------ #
    # Config encoding / decoding
    # ------------------------------------------------------------------ #

    def _params_to_config(self, normalized_params):
        config = get_default_config()

        if normalized_params is not None:
            for i, param_name in enumerate(self.param_names):
                low, high = self.param_bounds[param_name]
                val = low + normalized_params[i] * (high - low)
                if param_name in ["horizon", "hidden_size", "window_size"]:
                    config[param_name] = int(round(val))
                else:
                    config[param_name] = float(val)

        config["epochs"] = 8
        config["patience"] = 3
        config["min_epochs"] = 5
        config["batch_size"] = 512
        config["likelihood"] = "gaussian"
        config["activation"] = self.activation
        config["max_beta"] = 1.0
        config["beta_warmup_epochs"] = 2
        config["beta_schedule"] = "cosine"
        config["target_mode"] = self.target_mode
        if self.target_mode == "forward_return":
            config["fee_bps"] = 4.0
            config["trade_threshold"] = 0.0
            config["threshold_sweep"] = [
                0.0,
                0.00002,
                0.00005,
                0.0001,
                0.0002,
                0.0005,
            ]

        return config

    def _config_to_normalized_params(self, config):
        normalized = []
        for param_name in self.param_names:
            low, high = self.param_bounds[param_name]
            value = config.get(param_name, (low + high) / 2)
            normalized.append(np.clip((value - low) / (high - low), 0, 1))
        return np.array(normalized, dtype=float)

    def _write_best_checkpoint(self, entry):
        if self.output_dir is None or self.best_params is None:
            return
        best_config = self._params_to_config(self.best_params)
        checkpoint = {
            "best_fitness": self.best_fitness,
            "best_params": dict(zip(self.param_names, self.best_params.tolist())),
            "best_parameters": best_config,
            "best_config": best_config,
            "best_metrics": self.best_metrics,
            "best_entry": entry,
            "total_evaluations": self.evaluation_count,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "asset_files": self.asset_files,
            "target_mode": self.target_mode,
            "activation": self.activation,
            "n_folds": self.n_folds,
        }
        results_file = os.path.join(self.output_dir, "best_checkpoint.json")
        tmp = tempfile.NamedTemporaryFile(
            mode="w", dir=self.output_dir, delete=False, suffix=".tmp"
        )
        try:
            json.dump(checkpoint, tmp, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        finally:
            tmp.close()
        os.replace(tmp.name, results_file)

    def _save_cma_state(self, es, generation, no_improvement_count, last_best_fitness):
        """Pickle CMA state + optimizer bookkeeping for resume."""
        if self.output_dir is None:
            return
        state = {
            "es": es,
            "generation": generation,
            "no_improvement_count": no_improvement_count,
            "last_best_fitness": last_best_fitness,
            "best_fitness": self.best_fitness,
            "best_params": self.best_params,
            "best_config": self.best_config,
            "best_metrics": self.best_metrics,
            "best_entry": self.best_entry,
            "evaluation_count": self.evaluation_count,
            "results_log": list(self.results_log),
        }
        state_file = os.path.join(self.output_dir, "cma_state.pkl")
        tmp = tempfile.NamedTemporaryFile(
            dir=self.output_dir, delete=False, suffix=".tmp"
        )
        try:
            pickle.dump(state, tmp, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.flush()
            os.fsync(tmp.fileno())
        finally:
            tmp.close()
        os.replace(tmp.name, state_file)

    @staticmethod
    def _load_cma_state(path):
        """Load pickled CMA state from previous run."""
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ #
    # CMA objective (walk-forward + rejection + fold-variance penalty)
    # ------------------------------------------------------------------ #

    def objective(self, normalized_params):
        self.evaluation_count += 1
        self._set_eval_seed()

        try:
            config = self._params_to_config(normalized_params)
            config = validate_config(config)

            # Walk-forward CV
            folds = self._build_wf_folds(config)
            if not folds:
                self.logger.warning("No valid folds for this config.")
                return CMA_FAILURE_PENALTY

            fold_fitnesses = []
            fold_metrics_list = []
            for fold_idx, (train_loader, val_loader, fold_stats) in enumerate(folds):
                metrics = self._train_on_fold(
                    config, train_loader, val_loader, fold_stats
                )

                rejected, reason = self._metrics_rejected(metrics)
                if rejected:
                    self.logger.info(
                        f"  Fold {fold_idx}: REJECTED ({reason})"
                    )
                    return CMA_FAILURE_PENALTY

                fold_fit = score_metrics(metrics, config.get("target_mode"))
                fold_fitnesses.append(fold_fit)
                fold_metrics_list.append(metrics)

            # Aggregate: mean fitness minus fold-variance penalty
            mean_fitness = float(np.mean(fold_fitnesses))
            std_fitness = float(np.std(fold_fitnesses))
            fitness = mean_fitness - FOLD_STD_PENALTY * std_fitness

            # Multi-seed averaging: re-evaluate best fold with different seed
            if self.n_seeds > 1 and fitness > -5.0:
                seed_fitnesses = [fitness]
                orig_seed = self.seed
                for s in range(1, self.n_seeds):
                    self.seed = orig_seed + s * 1000
                    self._set_eval_seed()
                    # Re-run just the best fold with new seed
                    best_fold_idx = int(np.argmax(fold_fitnesses))
                    seed_metrics = self._train_on_fold(
                        config, folds[best_fold_idx][0], folds[best_fold_idx][1], folds[best_fold_idx][2]
                    )
                    seed_fit = score_metrics(seed_metrics, config.get("target_mode"))
                    seed_fitnesses.append(seed_fit)
                self.seed = orig_seed
                self._set_eval_seed()
                fitness = float(np.mean(seed_fitnesses))

            # Aggregate metrics (last fold's config values, mean numeric values)
            agg = {}
            for key in fold_metrics_list[0]:
                vals = [fm[key] for fm in fold_metrics_list]
                if isinstance(vals[0], (int, float)):
                    agg[key] = float(np.mean(vals))
                else:
                    agg[key] = vals[-1]  # keep last fold's sweep etc.
            agg["fold_std"] = std_fitness

            # Use last fold's config-specific values for logging
            last_metrics = fold_metrics_list[-1]
            correlation = agg["main_correlation"]
            directional_accuracy = agg["directional_accuracy"]
            long_short_edge = agg["long_short_edge"]
            strategy_net_return = agg["strategy_net_return"]
            strategy_threshold = last_metrics.get("strategy_threshold", 0.0)
            trade_coverage = agg["trade_coverage"]
            val_loss = agg["val_loss"]

            result_entry = {
                "evaluation": self.evaluation_count,
                "generation": self.generation,
                "timestamp": time.time(),
                "fitness": fitness,
                "mean_fold_fitness": mean_fitness,
                "fold_std": std_fitness,
                "main_correlation": correlation,
                "directional_accuracy": directional_accuracy,
                "long_short_edge": long_short_edge,
                "strategy_net_return": strategy_net_return,
                "strategy_threshold": strategy_threshold,
                "trade_coverage": trade_coverage,
                "val_loss": val_loss,
                "lr": config["learning_rate"],
                "gamma": config["gamma"],
                "horizon": config["horizon"],
                "hidden_size": config["hidden_size"],
                "prior_std": config["prior_std"],
                "rho_init": config["rho_init"],
                "window_size": config["window_size"],
            }

            self.results_log.append(result_entry)

            self.logger.info(
                f"Eval {self.evaluation_count:3d}: fitness={fitness:.4f} "
                f"(mean={mean_fitness:.4f} std={std_fitness:.4f}) | "
                f"corr={correlation:.4f} | dir={directional_accuracy:.4f} | "
                f"edge={long_short_edge:.6f} | net={strategy_net_return:.6f} | "
                f"thr={strategy_threshold:.6f} | cov={trade_coverage:.3f} | "
                f"val_loss={val_loss:.4f} | "
                f"lr={config['learning_rate']:.4f} | "
                f"gamma={config['gamma']:.4f} | "
                f"horizon={config['horizon']:4d} | "
                f"hidden={config['hidden_size']:3d} | "
                f"prior={config['prior_std']:.3f} | "
                f"rho={config['rho_init']:.2f} | "
                f"window={config['window_size']:3d} | "
                f"post_std={agg.get('avg_posterior_std', 0.0):.4f}"
            )

            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_params = normalized_params.copy()
                self.best_config = config.copy()
                self.best_metrics = agg
                self.best_entry = result_entry.copy()
                self._write_best_checkpoint(result_entry)
                self.logger.info(f"*** NEW BEST: fitness={fitness:.4f} ***")

            del fold_metrics_list, fold_fitnesses
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

            return -fitness

        except Exception as e:
            self.logger.warning(
                f"Eval {self.evaluation_count} failed: {str(e)[:100]}"
            )
            return CMA_FAILURE_PENALTY

    # ------------------------------------------------------------------ #
    # Run CMA loop
    # ------------------------------------------------------------------ #

    def optimize(self, output_dir="results/cma_optimization", resume_state=None):
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = torch.device("cpu")

        if resume_state is not None:
            es = resume_state["es"]
            generation = resume_state["generation"]
            no_improvement_count = resume_state["no_improvement_count"]
            last_best_fitness = resume_state["last_best_fitness"]
            self.best_fitness = resume_state["best_fitness"]
            self.best_params = resume_state["best_params"]
            self.best_config = resume_state["best_config"]
            self.best_metrics = resume_state["best_metrics"]
            self.best_entry = resume_state.get("best_entry")
            self.evaluation_count = resume_state["evaluation_count"]
            self.results_log = deque(resume_state.get("results_log", []), maxlen=100000)
            self.logger.info(
                f"CMA-ES RESUMED from generation {generation}, "
                f"best={self.best_fitness:.4f}, evals={self.evaluation_count}"
            )
        else:
            es = cma.CMAEvolutionStrategy(
                self.x0,
                self.sigma0,
                {
                    "popsize": self.population,
                    "maxiter": self.generations,
                    "bounds": [0, 1],
                    "seed": self.seed,
                    "verbose": 1,
                },
            )
            generation = 0
            no_improvement_count = 0
            last_best_fitness = -float("inf")

        self.logger.info(
            f"CMA-ES starting: {self.n_folds}-fold walk-forward, "
            f"pop={self.population}, gens={self.generations}"
        )

        start_time = time.time()

        while not es.stop():
            generation += 1
            self.generation = generation
            gen_start = time.time()

            self.logger.info(f"\nGeneration {generation}/{self.generations}")

            solutions = es.ask()

            fitnesses = []
            for solution in solutions:
                fitnesses.append(self.objective(solution))

            es.tell(solutions, fitnesses)

            gen_time = time.time() - gen_start
            valid_fitnesses = [f for f in fitnesses if f < CMA_FAILURE_PENALTY]
            best_gen_fitness = -min(valid_fitnesses) if valid_fitnesses else -float("inf")
            self.logger.info(
                f"Generation {generation} complete: "
                f"best_fitness={best_gen_fitness:.4f} | "
                f"time={gen_time:.1f}s"
            )

            if best_gen_fitness > last_best_fitness + 1e-4:
                last_best_fitness = best_gen_fitness
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            # Save state after each generation for resume
            self._save_cma_state(es, generation, no_improvement_count, last_best_fitness)

            if no_improvement_count >= 5:
                self.logger.info(
                    f"Early stopping: no improvement for "
                    f"{no_improvement_count} generations"
                )
                break

        total_time = time.time() - start_time

        if self.best_params is not None:
            best_config = self.best_config or self._params_to_config(
                self.best_params
            )
            best_params_dict = dict(
                zip(self.param_names, self.best_params.tolist())
            )
        else:
            best_config = None
            best_params_dict = None

        final_results = {
            "best_fitness": self.best_fitness,
            "best_params": best_params_dict,
            "best_parameters": best_config,
            "best_config": best_config,
            "best_metrics": self.best_metrics,
            "best_entry": self.best_entry,
            "total_evaluations": self.evaluation_count,
            "total_time": total_time,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "output_dir": output_dir,
            "asset_files": self.asset_files,
            "n_folds": self.n_folds,
            "fold_std_penalty": FOLD_STD_PENALTY,
            "popsize": self.population,
            "generations": self.generations,
            "target_mode": self.target_mode,
            "all_results": list(self.results_log),
        }

        results_file = os.path.join(output_dir, "optimization_results.json")
        tmp = tempfile.NamedTemporaryFile(
            mode="w", dir=output_dir, delete=False, suffix=".tmp"
        )
        try:
            json.dump(final_results, tmp, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        finally:
            tmp.close()
        os.replace(tmp.name, results_file)

        return final_results

    def evaluate_config(
        self, config_path, output_dir="results/cma_evaluate_config"
    ):
        """Single-split evaluation (no walk-forward) for a saved config."""
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        raw_config = self._read_config_file(config_path)
        config = merge_configs(get_default_config(), raw_config)
        config["activation"] = config.get("activation", self.activation)
        config["target_mode"] = config.get("target_mode", self.target_mode)
        config = validate_config(config)

        self.evaluation_count = 1
        self._set_eval_seed()
        train_dataset, val_dataset, asset_stats = (
            self._prepare_tensors_from_preloaded(config)
        )
        result = self._run_lightweight_training(
            config, train_dataset, val_dataset, asset_stats
        )
        metrics = result
        fitness = (
            metrics.get("combined_fitness", 0.0)
            if config.get("target_mode") == "forward_return"
            else metrics.get("main_correlation", 0.0)
        )
        evaluation = {
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config_path": config_path,
            "config": config,
            "fitness": fitness,
            "metrics": metrics,
            "asset_files": self.asset_files,
            "seed": self.seed,
        }
        results_file = os.path.join(output_dir, "evaluation.json")
        with open(results_file, "w") as f:
            json.dump(evaluation, f, indent=2)
        return evaluation


def run_cma_optimization(
    asset_files,
    generations=50,
    population=40,
    output_dir="results/cma_optimization",
    target_mode="delayed_reward",
    activation="leaky_relu",
    seed=42,
    start_config=None,
    evaluate_config=None,
    n_folds=N_FOLDS,
    n_seeds=1,
    resume_state=None,
):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_output_dir = os.path.join(output_dir, f"cma_opt_{timestamp}")

    optimizer = CMAOptimizer(
        asset_files=asset_files,
        generations=generations,
        population=population,
        target_mode=target_mode,
        activation=activation,
        seed=seed,
        start_config=start_config,
        n_folds=n_folds,
        n_seeds=n_seeds,
    )
    if evaluate_config:
        return optimizer.evaluate_config(evaluate_config, full_output_dir)
    return optimizer.optimize(full_output_dir, resume_state=resume_state)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CMA-ES optimization for BNN hyperparameters"
    )
    parser.add_argument(
        "--assets", required=True, help="Comma-separated asset file paths"
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Number of generations (default: 50)",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=40,
        help="Population size (default: 40)",
    )
    parser.add_argument(
        "--output-dir",
        default="results/cma_optimization",
        help="Base output directory",
    )
    parser.add_argument(
        "--target-mode",
        choices=["delayed_reward", "forward_return"],
        default="delayed_reward",
        help="Training target construction",
    )
    parser.add_argument(
        "--activation",
        choices=["leaky_relu", "npn"],
        default="leaky_relu",
        help="Hidden activation function",
    )
    parser.add_argument("--seed", type=int, default=42, help="CMA/training seed")
    parser.add_argument(
        "--start-config",
        help="JSON config/checkpoint to use as CMA initial point",
    )
    parser.add_argument(
        "--evaluate-config",
        help="JSON config/checkpoint to train/evaluate once without CMA",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=N_FOLDS,
        help=f"Walk-forward CV folds (default: {N_FOLDS})",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=1,
        help="Number of seeds for multi-seed fitness averaging (default: 1)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to cma_state.pkl to resume previous CMA-ES run",
    )

    args = parser.parse_args()

    asset_files = [f.strip() for f in args.assets.split(",")]

    resume_state = (
        CMAOptimizer._load_cma_state(args.resume)
        if args.resume is not None
        else None
    )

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
        resume_state=resume_state,
    )


if __name__ == "__main__":
    main()
