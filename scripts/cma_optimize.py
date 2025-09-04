#!/usr/bin/env python3
"""
CMA-ES optimization for BNN hyperparameters
Separated from CLI for clean separation of concerns
"""

import os
import sys
import time
import json
import gc
from typing import List, Dict, Any

import cma
import numpy as np
import torch
import pandas as pd
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_default_config, validate_config
from src.preprocessing import BitcoinPreprocessor


class CMAOptimizer:

    def __init__(
        self, asset_files: List[str], generations: int = 50, population: int = 40
    ):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population

        import logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO, format="%(message)s")

        self.param_bounds = {
            "learning_rate": (0.0028, 0.0034),
            "gamma": (0.9954, 0.9960),
            "horizon": (1150, 1250),
            "hidden_size": (295, 320),
            "prior_std": (1.7, 2.3),
            "window_size": (235, 265),
        }

        self.param_names = list(self.param_bounds.keys())

        self.x0 = self._get_initial_params()
        self.sigma0 = 0.3

        self.evaluation_count = 0
        self.best_fitness = -float("inf")
        self.best_params = None
        self.results_log = []

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.preloaded_data = self._preload_data()
        self.dataset_cache = {}
        self.loader_cache = {}
        self.model_cache = {}
        self.scaler = torch.cuda.amp.GradScaler() if self.device.type == "cuda" else None

    def _get_initial_params(self) -> List[float]:
        base_config = get_default_config()

        x0 = []
        for param in self.param_names:
            current_val = base_config.get(
                param, (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2
            )
            low, high = self.param_bounds[param]
            normalized = (current_val - low) / (high - low)
            x0.append(np.clip(normalized, 0, 1))

        return x0

    def _preload_data(self) -> Dict[str, Any]:
        """Loads all asset data into memory once."""
        data = {}
        self.logger.info("Pre-loading all asset data...")
        for i, asset_file in enumerate(self.asset_files):
            asset_name = f"asset_{i}"
            df = pl.read_csv(asset_file).select("open").tail(150000 if "btc" in asset_file.lower() else 200000).to_pandas()
            data[asset_name] = df.reset_index(drop=True)
        self.logger.info("Data pre-loading complete.")
        return data

    def _get_dataset_cache_key(self, config: Dict[str, Any]) -> str:
        return f"{config['gamma']:.6f}_{config['horizon']}_{config['window_size']}"
    
    def _create_datasets_from_preloaded(self, config: Dict[str, Any]):
        """Creates train/val datasets from preloaded data for a given config."""
        cache_key = self._get_dataset_cache_key(config)
        if cache_key in self.dataset_cache:
            return self.dataset_cache[cache_key]
            
        from src.training.core import MultiAssetDataset

        asset_splits = {}
        for asset_name, df in self.preloaded_data.items():
            split_point = int(len(df) * 0.8)
            gap = config["horizon"] + config["window_size"] + 100
            train_df, val_df = df.iloc[: split_point - gap], df.iloc[split_point:]

            preprocessor = BitcoinPreprocessor(
                gamma=config["gamma"], horizon=config["horizon"]
            )
            preprocessor.preprocess_for_training(
                train_df, config["window_size"], fit_stats=True
            )
            asset_splits[asset_name] = (train_df, val_df, preprocessor)

        train_data = {a: (data[0], None, data[2]) for a, data in asset_splits.items()}
        val_data = {a: (data[1], None, data[2]) for a, data in asset_splits.items()}

        train_dataset = MultiAssetDataset(
            train_data, config["window_size"], stride=8, config=config
        )
        val_dataset = MultiAssetDataset(
            val_data, config["window_size"], stride=25, config=config
        )

        result = (train_dataset, val_dataset)
        self.dataset_cache[cache_key] = result
        return result
    
    def _get_or_create_loaders(self, config: Dict[str, Any], train_dataset, val_dataset):
        """Cache DataLoaders to avoid object creation overhead"""
        from torch.utils.data import DataLoader
        
        cache_key = self._get_dataset_cache_key(config)
        
        if cache_key in self.loader_cache:
            return self.loader_cache[cache_key]
            
        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )
        
        loaders = (train_loader, val_loader)
        self.loader_cache[cache_key] = loaders
        return loaders
    
    def _get_model_key(self, config: Dict[str, Any]) -> str:
        return f"{config['window_size']}_{config['hidden_size']}_{config['likelihood']}"
    
    def _get_or_create_model(self, config: Dict[str, Any]):
        """Get cached model and optimizer or create new ones"""
        model_key = self._get_model_key(config)
        
        if model_key not in self.model_cache:
            from src.models import BNN
            import copy
            
            model = BNN(
                window_size=config["window_size"],
                bnn_sizes=[
                    config["hidden_size"],
                    config["hidden_size"] // 2,
                    (2 if config["likelihood"] == "gaussian" else 1),
                ],
                prior_std=config["prior_std"],
                likelihood=config["likelihood"],
            ).to(self.device)
            
            # Store initial state for resetting
            initial_state = copy.deepcopy(model.state_dict())
            
            self.model_cache[model_key] = (model, initial_state)
        
        model, initial_state = self.model_cache[model_key]
        
        # Reset model to initial state
        import copy
        model.load_state_dict(copy.deepcopy(initial_state))
        
        # Update prior_std if it changed
        if hasattr(model, 'prior_std'):
            model.prior_std = config["prior_std"]
        
        # Create fresh optimizer for this evaluation
        optimizer = torch.optim.AdamW(
            list(model.parameters()), lr=config["learning_rate"], weight_decay=1e-5
        )
        
        return model, optimizer, self.scaler
    
    def _run_lightweight_training(self, config: Dict[str, Any], train_dataset, val_dataset, asset_stats):
        """Lightweight training that reuses cached components"""
        from src.training.core import _batch_train_step, evaluate_model
        from src.utils import beta_schedule
        
        model, optimizer, scaler = self._get_or_create_model(config)
        train_loader, val_loader = self._get_or_create_loaders(config, train_dataset, val_dataset)
        
        best_fitness = -float("inf")
        plateau_counter = 0
        
        for epoch in range(config["epochs"]):
            model.train()
            
            beta_warmup_epochs = config.get("beta_warmup_epochs", 20)
            warmup_ratio = (
                beta_warmup_epochs / config["epochs"] if config["epochs"] > 0 else 0.0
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
                x_price, target = x_price.to(self.device), target.to(self.device)
                loss_tensor = _batch_train_step(
                    model,
                    optimizer,
                    x_price,
                    target,
                    len(train_loader.dataset),
                    beta,
                    scaler=scaler,
                )
                epoch_train_losses.append(loss_tensor)
            
            val_metrics = evaluate_model(model, val_loader, self.device)
            main_correlation = val_metrics["main_correlation"]
            
            if main_correlation > best_fitness:
                best_fitness = main_correlation
                plateau_counter = 0
            else:
                plateau_counter += 1
                
            patience = config.get("patience", 30)
            if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
                break
        
        # Create result object compatible with original interface
        from src.training.results import TrainingResult, TrainingMetrics
        
        final_metrics = TrainingMetrics(
            train_loss=torch.stack(epoch_train_losses).mean().item() if epoch_train_losses else 0.0,
            val_loss=val_metrics["val_loss"],
            main_correlation=main_correlation,
            combined_fitness=main_correlation,
            kl_divergence=0.0,
        )
        
        result = TrainingResult(
            model=model,
            multitask_wrapper=None,
            config=config,
            history={},
            final_metrics=final_metrics,
            asset_stats=asset_stats,
            duration=0.0,
        )
        
        return result

    def _params_to_config(self, normalized_params: List[float]) -> Dict[str, Any]:
        config = get_default_config()

        if normalized_params is not None:
            for i, param_name in enumerate(self.param_names):
                low, high = self.param_bounds[param_name]
                val = low + normalized_params[i] * (high - low)
                if param_name in ["horizon", "hidden_size", "window_size"]:
                    config[param_name] = int(round(val))
                else:
                    config[param_name] = float(val)

        config["epochs"] = 20
        config["patience"] = 5
        config["min_epochs"] = 10
        config["batch_size"] = 512
        config["likelihood"] = "gaussian"

        return config

    def objective(self, normalized_params: List[float]) -> float:
        self.evaluation_count += 1

        try:
            config = self._params_to_config(normalized_params)
            config = validate_config(config)

            train_dataset, val_dataset = self._create_datasets_from_preloaded(config)
            if len(train_dataset) == 0 or len(val_dataset) == 0:
                self.logger.warning("No data for this config, returning poor fitness.")
                return 10.0
            asset_stats = train_dataset.asset_stats

            result = self._run_lightweight_training(config, train_dataset, val_dataset, asset_stats)

            if result is None or result.final_metrics is None:
                raise ValueError("Training failed - no result returned")

            correlation = result.final_metrics.main_correlation
            val_loss = getattr(result.final_metrics, "val_loss", float("inf"))
            kl_div = getattr(result.final_metrics, "kl_divergence", "N/A")
            final_loss = getattr(result.final_metrics, "train_loss", "N/A")

            # Multi-objective fitness: balance correlation and uncertainty calibration
            # Higher correlation is better, lower val_loss is better
            if val_loss != "N/A" and val_loss != float("inf"):
                # Normalize val_loss to reasonable scale (typical range 0.1-2.0)
                normalized_val_loss = min(val_loss / 2.0, 1.0)
                # Fitness combines correlation (maximize) with calibration (minimize loss)
                fitness = correlation - 0.3 * normalized_val_loss
            else:
                fitness = correlation

            self.results_log.append(
                {
                    "evaluation": self.evaluation_count,
                    "params": dict(zip(self.param_names, normalized_params)),
                    "config": config,
                    "fitness": fitness,
                    "main_correlation": correlation,
                    "val_loss": val_loss,
                    "kl_divergence": kl_div,
                    "final_loss": final_loss,
                    "duration": result.duration,
                }
            )

            self.logger.info(
                f"Eval {self.evaluation_count:3d}: fitness={fitness:.4f} | "
                f"corr={correlation:.4f} | val_loss={val_loss:.4f} | "
                f"lr={config['learning_rate']:.4f} | "
                f"gamma={config['gamma']:.4f} | "
                f"horizon={config['horizon']:4d} | "
                f"hidden={config['hidden_size']:3d} | "
                f"prior={config['prior_std']:.3f} | "
                f"window={config['window_size']:3d}"
            )

            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_params = normalized_params.copy()
                self.logger.info(f"*** NEW BEST: fitness={fitness:.4f} ***")

            del result
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            torch.mps.empty_cache() if torch.backends.mps.is_available() else None
            gc.collect()

            return -fitness

        except Exception as e:
            self.logger.warning(f"Eval {self.evaluation_count} failed: {str(e)[:100]}")
            gc.collect()
            return 10.0

    def optimize(self, output_dir: str = "results/cma_optimization"):
        os.makedirs(output_dir, exist_ok=True)

        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
            # Enable TF32 for 2x speedup on Ampere+ GPUs
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = "cpu"

        self.logger.info(
            "CMA-ES optimization starting with dynamic data loading per evaluation."
        )

        es = cma.CMAEvolutionStrategy(
            self.x0,
            self.sigma0,
            {
                "popsize": self.population,
                "maxiter": self.generations,
                "bounds": [0, 1],
                "verbose": 1,
            },
        )

        start_time = time.time()
        generation = 0
        no_improvement_count = 0
        last_best_fitness = -float("inf")

        while not es.stop():
            generation += 1
            gen_start = time.time()

            self.logger.info(f"\nGeneration {generation}/{self.generations}")

            solutions = es.ask()

            fitnesses = []
            for solution in solutions:
                fitnesses.append(self.objective(solution))

            es.tell(solutions, fitnesses)

            gen_time = time.time() - gen_start
            best_gen_fitness = -min(fitnesses)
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

            if no_improvement_count >= 5:
                self.logger.info(
                    f"Early stopping: no improvement for {no_improvement_count} generations"
                )
                break

        total_time = time.time() - start_time

        best_config = self._params_to_config(self.best_params)

        final_results = {
            "best_fitness": self.best_fitness,
            "best_params": dict(zip(self.param_names, self.best_params)),
            "best_config": best_config,
            "total_evaluations": self.evaluation_count,
            "total_time": total_time,
            "asset_files": self.asset_files,
            "all_results": self.results_log,
        }

        results_file = os.path.join(output_dir, "optimization_results.json")
        with open(results_file, "w") as f:
            json.dump(final_results, f, indent=2)

        return final_results


def run_cma_optimization(
    asset_files: List[str],
    generations: int = 50,
    population: int = 40,
    output_dir: str = "results/cma_optimization",
):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_output_dir = os.path.join(output_dir, f"cma_opt_{timestamp}")

    optimizer = CMAOptimizer(
        asset_files=asset_files, generations=generations, population=population
    )
    return optimizer.optimize(full_output_dir)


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
        "--population", type=int, default=40, help="Population size (default: 40)"
    )
    parser.add_argument(
        "--output-dir", default="results/cma_optimization", help="Base output directory"
    )

    args = parser.parse_args()

    asset_files = [f.strip() for f in args.assets.split(",")]

    result = run_cma_optimization(
        asset_files=asset_files,
        generations=args.generations,
        population=args.population,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
