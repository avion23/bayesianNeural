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

# Add parent directory to path for direct script execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_default_config, validate_config, get_preset_config
from src.training.core import load_asset_data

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
            'learning_rate': (0.0008, 0.004),
            'gamma': (0.994, 0.999),
            'horizon': (500, 2000),
            'hidden_size': (200, 400),
            'batch_size': (150, 256),
            'vol_weight': (0.1, 0.5),
            'prior_std': (0.3, 2.0),
        }
        
        self.param_names = list(self.param_bounds.keys())
        
        self.x0 = self._get_initial_params()
        self.sigma0 = 0.3
        
        self.evaluation_count = 0
        self.best_fitness = -float('inf')
        self.best_params = None
        self.results_log = []
        
        self.device = None
        self.train_dataset = None
        self.val_dataset = None
        self.asset_stats = None
    
    def _get_initial_params(self) -> List[float]:
        base_config = get_default_config()
        
        x0 = []
        for param in self.param_names:
            current_val = base_config.get(param, (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2)
            low, high = self.param_bounds[param]
            normalized = (current_val - low) / (high - low)
            x0.append(np.clip(normalized, 0, 1))
        
        return x0
    
    def _params_to_config(self, normalized_params: List[float]) -> Dict[str, Any]:
        config = get_default_config()
        
        for i, param_name in enumerate(self.param_names):
            low, high = self.param_bounds[param_name]
            val = low + normalized_params[i] * (high - low)
            if param_name in ['horizon','hidden_size','batch_size']:
                config[param_name] = int(round(val))
            else:
                config[param_name] = float(val)
        
        config['epochs'] = 50
        config['patience'] = 15
        config['min_epochs'] = 20
        
        return config
    
    def _preload_data(self, config: Dict[str, Any]):
        self.train_dataset, self.val_dataset = load_asset_data(self.asset_files, config)
        self.asset_stats = self.train_dataset.asset_stats
    
    def objective(self, normalized_params: List[float]) -> float:
        self.evaluation_count += 1
        
        try:
            config = self._params_to_config(normalized_params)
            config = validate_config(config)
            
            result = run_training(
                config, 
                asset_files=self.asset_files,
                device=self.device,
                preloaded_data=(self.train_dataset, self.val_dataset, self.asset_stats)
            )
            
            if result is None or result.final_metrics is None:
                raise ValueError("Training failed - no result returned")
            
            fitness = 0.8 * result.final_metrics.main_correlation + 0.2 * result.final_metrics.vol_correlation
            
            kl_div = getattr(result.final_metrics, 'kl_divergence', 'N/A')
            final_loss = getattr(result.final_metrics, 'loss', 'N/A')
            
            self.results_log.append({
                'evaluation': self.evaluation_count,
                'params': dict(zip(self.param_names, normalized_params)),
                'config': config,
                'fitness': fitness,
                'main_correlation': result.final_metrics.main_correlation,
                'vol_correlation': result.final_metrics.vol_correlation,
                'kl_divergence': kl_div,
                'final_loss': final_loss,
                'duration': result.duration
            })
            
            self.logger.info(f"Eval {self.evaluation_count:3d}: fitness={fitness:.4f} | "
                           f"main_corr={result.final_metrics.main_correlation:.4f} | "
                           f"vol_corr={result.final_metrics.vol_correlation:.4f} | "
                           f"lr={config['learning_rate']:.4f} | "
                           f"gamma={config['gamma']:.4f} | "
                           f"horizon={config['horizon']:4d} | "
                           f"hidden={config['hidden_size']:3d} | "
                           f"batch={config['batch_size']:3d} | "
                           f"vol_w={config['vol_weight']:.3f} | "
                           f"prior={config['prior_std']:.3f}")
            
            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_params = normalized_params.copy()
                self.logger.info(f"*** NEW BEST: fitness={fitness:.4f} ***")
            
            del result
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            torch.mps.empty_cache() if torch.backends.mps.is_available() else None
            
            return -fitness
            
        except Exception as e:
            self.logger.warning(f"Eval {self.evaluation_count} failed: {str(e)[:100]}")
            gc.collect()
            return 10.0
    
    def optimize(self, output_dir: str = "results/cma_optimization"):
        os.makedirs(output_dir, exist_ok=True)
        
        init_config = validate_config(self._params_to_config(self.x0))
        self._preload_data(init_config)
        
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
            
            self.logger.info(f"\n=== Generation {generation}/{self.generations} ===")
            
            solutions = es.ask()
            
            fitnesses = []
            for solution in solutions:
                fitness = self.objective(solution)
                fitnesses.append(fitness)
            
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
    """
    Run CMA-ES optimization as a standalone function 
    to support direct library call from CLI
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_output_dir = f"{output_dir}_{timestamp}" if not output_dir.endswith(timestamp) else output_dir
    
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
    parser.add_argument("--output-dir", default="results/cma_optimization", help="Output directory")
    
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