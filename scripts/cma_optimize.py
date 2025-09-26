#!/usr/bin/env python3
"""
CMA-ES optimization for BNN hyperparameters
Separated from CLI for clean separation of concerns
"""

import os
import sys
import time
import json
import cma
import numpy as np
import torch
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_default_config, validate_config
from src.preprocessing import BitcoinPreprocessor


class CMAOptimizer:

    def __init__(
        self, asset_files, generations = 50, population = 40
    ):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population

        import logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO, format="%(message)s")

        self.param_bounds = {
            "learning_rate": (0.0001, 0.01),
            "gamma": (0.90, 0.9999),
            "horizon": (200, 3000),       # Expanded upper bound (hit 1999 before)
            "hidden_size": (32, 512),     # Expanded lower bound (best was 65 near min)
            "prior_std": (0.5, 3.0),
            "window_size": (50, 500),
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
        self.scaler = torch.cuda.amp.GradScaler() if self.device.type == "cuda" else None

    def _get_initial_params(self):
        best_params = {
            "learning_rate": 0.0032,
            "gamma": 0.9994,
            "horizon": 500,
            "hidden_size": 65,
            "prior_std": 1.056,
            "window_size": 89,
        }

        x0 = []
        for param in self.param_names:
            current_val = best_params.get(param,
                (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2
            )
            low, high = self.param_bounds[param]
            normalized = (current_val - low) / (high - low)
            x0.append(np.clip(normalized, 0, 1))

        return x0

    def _preload_data(self):
        data = {}
        self.logger.info("Pre-loading all asset data...")
        for i, asset_file in enumerate(self.asset_files):
            asset_name = f"asset_{i}"
            df = pl.read_csv(asset_file).tail(150000 if "btc" in asset_file.lower() else 200000)
            data[asset_name] = df
        self.logger.info("Data pre-loading complete.")
        return data

    def _prepare_tensors_from_preloaded(self, config):
        from src.data_preparation import prepare_tensors
        from torch.utils.data import TensorDataset
        
        train_tensors, val_tensors, asset_stats = prepare_tensors(
            preloaded_data=self.preloaded_data, config=config
        )
        train_dataset = TensorDataset(train_tensors[0], train_tensors[1])
        val_dataset = TensorDataset(val_tensors[0], val_tensors[1])
        
        return train_dataset, val_dataset, asset_stats
    
    def _run_lightweight_training(self, config, train_dataset, val_dataset, asset_stats):
        from src.models import BNN
        from src.training.core import _batch_train_step, evaluate_model
        from src.utils import beta_schedule
        from torch.utils.data import DataLoader

        model = BNN(
            window_size=config["window_size"],
            bnn_sizes=[
                config["hidden_size"],
                config["hidden_size"] // 2,
                (2 if config["likelihood"] == "gaussian" else 1),
            ],
            prior_std=config["prior_std"],
            likelihood=config["likelihood"],
            num_features=5,
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(
            list(model.parameters()), lr=config["learning_rate"], weight_decay=1e-5
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0
        )
        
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
                    scaler=self.scaler,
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
        
        final_metrics = {
            "train_loss": torch.stack(epoch_train_losses).mean().item() if epoch_train_losses else 0.0,
            "val_loss": val_metrics["val_loss"],
            "main_correlation": main_correlation,
            "combined_fitness": main_correlation,
            "kl_divergence": 0.0,
        }

        result = {
            "final_metrics": final_metrics,
            "duration": 0.0,
        }

        del model, optimizer, train_loader, val_loader
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return result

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

        return config

    def objective(self, normalized_params):
        self.evaluation_count += 1

        try:
            config = self._params_to_config(normalized_params)
            config = validate_config(config)

            train_dataset, val_dataset, asset_stats = self._prepare_tensors_from_preloaded(config)
            if len(train_dataset) == 0 or len(val_dataset) == 0:
                self.logger.warning("No data for this config, returning poor fitness.")
                return 10.0

            result = self._run_lightweight_training(config, train_dataset, val_dataset, asset_stats)

            if result is None or result["final_metrics"] is None:
                raise ValueError("Training failed - no result returned")

            correlation = result["final_metrics"]["main_correlation"]
            val_loss = result["final_metrics"].get("val_loss", float("inf"))
            kl_div = result["final_metrics"].get("kl_divergence", "N/A")
            final_loss = result["final_metrics"].get("train_loss", "N/A")

            if val_loss != "N/A" and val_loss != float("inf"):
                normalized_val_loss = min(val_loss / 2.0, 1.0)
                fitness = correlation - 0.3 * normalized_val_loss
            else:
                fitness = correlation

            result_entry = {
                "evaluation": self.evaluation_count,
                "fitness": fitness,
                "main_correlation": correlation,
                "val_loss": val_loss,
                "lr": config["learning_rate"],
                "gamma": config["gamma"],
                "horizon": config["horizon"],
                "hidden_size": config["hidden_size"],
                "prior_std": config["prior_std"],
                "window_size": config["window_size"],
            }

            self.results_log.append(result_entry)
            if len(self.results_log) > 100:
                self.results_log.pop(0)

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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

            return -fitness

        except Exception as e:
            self.logger.warning(f"Eval {self.evaluation_count} failed: {str(e)[:100]}")
            return 10.0

    def optimize(self, output_dir = "results/cma_optimization"):
        os.makedirs(output_dir, exist_ok=True)

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = torch.device("cpu")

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

        if self.best_params is not None:
            best_config = self._params_to_config(self.best_params)
            best_params_dict = dict(zip(self.param_names, self.best_params))
        else:
            best_config = None
            best_params_dict = None

        final_results = {
            "best_fitness": self.best_fitness,
            "best_params": best_params_dict,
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
    asset_files,
    generations = 50,
    population = 40,
    output_dir = "results/cma_optimization",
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
