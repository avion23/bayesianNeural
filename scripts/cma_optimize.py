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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_default_config, validate_config
from src.training.core import load_asset_data
from src.preprocessing import BitcoinPreprocessor

class CMAOptimizer:
    
    def __init__(self, asset_files: List[str], generations: int = 50, 
                 population: int = 20):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population
        
        import logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO, format='%(message)s')
        
        self.param_bounds = {
            'learning_rate': (0.0025, 0.0040),
            'gamma': (0.994, 0.997),
            'horizon': (900, 1300),
            'hidden_size': (256, 384),
            'prior_std': (1.0, 3.0),
            'window_size': (200, 320),
        }
        
        self.param_names = list(self.param_bounds.keys())
        
        self.x0 = self._get_initial_params()
        self.sigma0 = 0.3
        
        self.evaluation_count = 0
        self.best_fitness = -float('inf')
        self.best_params = None
        self.results_log = []
        
        self.device = None
        self.preloaded_data = self._preload_data()
    
    def _get_initial_params(self) -> List[float]:
        base_config = get_default_config()
        
        x0 = []
        for param in self.param_names:
            current_val = base_config.get(param, (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2)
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
            df = pd.read_csv(asset_file)
            slice_len = 150000 if 'btc' in asset_file.lower() else 200000
            data[asset_name] = df.tail(slice_len).reset_index(drop=True)
        self.logger.info("Data pre-loading complete.")
        return data
    
    def _create_datasets_from_preloaded(self, config: Dict[str, Any]):
        """Creates train/val datasets from preloaded data for a given config."""
        from src.training.core import MultiAssetDataset
        
        asset_splits = {}
        for asset_name, df in self.preloaded_data.items():
            split_point = int(len(df) * 0.8)
            gap = config['horizon'] + config['window_size'] + 100
            train_df, val_df = df.iloc[:split_point-gap], df.iloc[split_point:]

            preprocessor = BitcoinPreprocessor(gamma=config['gamma'], horizon=config['horizon'])
            preprocessor.preprocess_for_training(train_df, config['window_size'], fit_stats=True)
            asset_splits[asset_name] = (train_df, val_df, preprocessor)
        
        train_data = {a: (data[0], None, data[2]) for a, data in asset_splits.items()}
        val_data = {a: (data[1], None, data[2]) for a, data in asset_splits.items()}

        train_dataset = MultiAssetDataset(train_data, config['window_size'], stride=8, config=config)
        val_dataset = MultiAssetDataset(val_data, config['window_size'], stride=25, config=config)
        
        return train_dataset, val_dataset
    
    def _params_to_config(self, normalized_params: List[float]) -> Dict[str, Any]:
        config = get_default_config() 
        
        for i, param_name in enumerate(self.param_names):
            low, high = self.param_bounds[param_name]
            val = low + normalized_params[i] * (high - low)
            if param_name in ['horizon','hidden_size', 'window_size']: 
                config[param_name] = int(round(val))
            else:
                config[param_name] = float(val)
        
        config['epochs'] = 50 
        config['patience'] = 15 
        config['min_epochs'] = 10 
        config['likelihood'] = 'gaussian'
        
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
            
            result = run_training(
                config, 
                device=self.device, 
                preloaded_data=(train_dataset, val_dataset, asset_stats)
            )
            
            if result is None or result.final_metrics is None:
                raise ValueError("Training failed - no result returned")
            
            correlation = result.final_metrics.main_correlation
            val_loss = getattr(result.final_metrics, 'val_loss', float('inf'))
            kl_div = getattr(result.final_metrics, 'kl_divergence', 'N/A')
            final_loss = getattr(result.final_metrics, 'train_loss', 'N/A') 
            
            # Multi-objective fitness: balance correlation and uncertainty calibration
            # Higher correlation is better, lower val_loss is better
            if val_loss != 'N/A' and val_loss != float('inf'):
                # Normalize val_loss to reasonable scale (typical range 0.1-2.0)
                normalized_val_loss = min(val_loss / 2.0, 1.0)  
                # Fitness combines correlation (maximize) with calibration (minimize loss)
                fitness = correlation - 0.3 * normalized_val_loss
            else:
                fitness = correlation
            
            self.results_log.append({
                'evaluation': self.evaluation_count,
                'params': dict(zip(self.param_names, normalized_params)),
                'config': config,
                'fitness': fitness,
                'main_correlation': correlation,
                'val_loss': val_loss,
                'kl_divergence': kl_div,
                'final_loss': final_loss,
                'duration': result.duration
            })
            
            self.logger.info(f"Eval {self.evaluation_count:3d}: fitness={fitness:.4f} | "
                           f"corr={correlation:.4f} | val_loss={val_loss:.4f} | "
                           f"lr={config['learning_rate']:.4f} | "
                           f"gamma={config['gamma']:.4f} | "
                           f"horizon={config['horizon']:4d} | "
                           f"hidden={config['hidden_size']:3d} | "
                           f"prior={config['prior_std']:.3f} | "
                           f"window={config['window_size']:3d}") 
            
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
            self.device = 'mps'
        elif torch.cuda.is_available():
            self.device = 'cuda'
        else:
            self.device = 'cpu'

        self.logger.info("CMA-ES optimization starting with dynamic data loading per evaluation.")
        
        es = cma.CMAEvolutionStrategy(self.x0, self.sigma0, {
            'popsize': self.population,
            'maxiter': self.generations,
            'bounds': [0, 1],
            'verbose': 1
        })
        
        start_time = time.time()
        generation = 0
        no_improvement_count = 0
        last_best_fitness = -float('inf')
        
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
            self.logger.info(f"Generation {generation} complete: "
                           f"best_fitness={best_gen_fitness:.4f} | "
                           f"time={gen_time:.1f}s")
            
            if best_gen_fitness > last_best_fitness + 1e-4:
                last_best_fitness = best_gen_fitness
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                
            if no_improvement_count >= 3:
                self.logger.info(f"Early stopping: no improvement for {no_improvement_count} generations")
                break
        
        total_time = time.time() - start_time
        
        best_config = self._params_to_config(self.best_params)
        
        final_results = {
            'best_fitness': self.best_fitness,
            'best_params': dict(zip(self.param_names, self.best_params)),
            'best_config': best_config,
            'total_evaluations': self.evaluation_count,
            'total_time': total_time,
            'asset_files': self.asset_files,
            'all_results': self.results_log
        }
        
        results_file = os.path.join(output_dir, 'optimization_results.json')
        with open(results_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        return final_results


def run_cma_optimization(
    asset_files: List[str], 
    generations: int = 50, 
    population: int = 20,
    output_dir: str = "results/cma_optimization"
):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_output_dir = os.path.join(output_dir, f"cma_opt_{timestamp}")
    
    optimizer = CMAOptimizer(
        asset_files=asset_files,
        generations=generations,
        population=population
    )
    return optimizer.optimize(full_output_dir)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="CMA-ES optimization for BNN hyperparameters")
    parser.add_argument("--assets", required=True, help="Comma-separated asset file paths")
    parser.add_argument("--generations", type=int, default=50, help="Number of generations (default: 50)")
    parser.add_argument("--population", type=int, default=20, help="Population size (default: 20)")
    parser.add_argument("--output-dir", default="results/cma_optimization", help="Base output directory") 
    
    args = parser.parse_args()
    
    asset_files = [f.strip() for f in args.assets.split(',')]
    
    result = run_cma_optimization(
        asset_files=asset_files,
        generations=args.generations,
        population=args.population,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()