#!/usr/bin/env python3.11

import argparse
import os
import json
import time
import gc
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
import cma
import numpy as np
import torch

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training
from src.training.core import load_asset_data
from src.training.config import get_default_config, validate_config

class CMAOptimizer:
    
    def __init__(self, asset_files: List[str], generations: int = 50, 
                 population: int = 20):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population
        
        self.param_bounds = {
            'learning_rate': (0.0005, 0.005),
            'gamma': (0.994, 0.999),
            'horizon': (500, 2000),
            'hidden_size': (64, 512),
            'batch_size': (32, 256),
            'vol_weight': (0.05, 0.5),
            'prior_std': (0.3, 1.0),
        }
        
        self.param_names = list(self.param_bounds.keys())
        
        self.x0 = self._get_initial_params()
        self.sigma0 = 0.3
        
        self.evaluation_count = 0
        self.best_fitness = -float('inf')
        self.best_params = None
        self.results_log = []
        
        # Use CPU due to confirmed MPS matmul bugs with BNNs
        self.device = 'cpu'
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
        print("Loading datasets (once)...")
        self.train_dataset, self.val_dataset = load_asset_data(self.asset_files, config)
        self.asset_stats = self.train_dataset.asset_stats
        print(f"Cached datasets: train={len(self.train_dataset)}, val={len(self.val_dataset)}")
    
    def objective(self, normalized_params: List[float]) -> float:
        self.evaluation_count += 1
        
        try:
            config = self._params_to_config(normalized_params)
            config = validate_config(config)
            
            print(f"Evaluation {self.evaluation_count}: "
                  f"lr={config['learning_rate']:.5f}, "
                  f"gamma={config['gamma']:.4f}, "
                  f"hidden={config['hidden_size']}, "
                  f"horizon={config['horizon']}, "
                  f"prior_std={config['prior_std']:.3f}")
            
            result = run_training(
                config, 
                device=self.device,
                preloaded_data=(self.train_dataset, self.val_dataset, self.asset_stats)
            )
            
            fitness = (
                0.8 * result.final_metrics.main_correlation +
                0.2 * result.final_metrics.vol_correlation
            )
            
            self.results_log.append({
                'evaluation': self.evaluation_count,
                'params': dict(zip(self.param_names, normalized_params)),
                'config': config,
                'fitness': fitness,
                'main_correlation': result.final_metrics.main_correlation,
                'vol_correlation': result.final_metrics.vol_correlation,
                'duration': result.duration
            })
            
            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_params = normalized_params.copy()
                print(f"    New best fitness: {fitness:.4f}")
            else:
                print(f"    Fitness: {fitness:.4f}")
            
            del result
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            
            return -fitness
            
        except Exception as e:
            print(f"    Evaluation failed: {e}")
            gc.collect()
            return 10.0
    
    def optimize(self, output_dir: str = "results/cma_optimization"):
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Starting CMA-ES optimization")
        print(f"Assets: {self.asset_files}")
        print(f"Generations: {self.generations}, Population: {self.population}")
        print(f"Output: {output_dir}")
        print(f"Parameter space: {self.param_names}")
        print("-" * 60)
        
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
        
        while not es.stop():
            generation += 1
            print(f"\nGeneration {generation}/{self.generations}")
            
            solutions = es.ask()
            
            fitnesses = []
            for solution in solutions:
                fitness = self.objective(solution)
                fitnesses.append(fitness)
            
            es.tell(solutions, fitnesses)
            
            gen_best = min(fitnesses)
            gen_mean = np.mean(fitnesses)
            print(f"Generation {generation} summary: best={-gen_best:.4f}, mean={-gen_mean:.4f}")
            
            self._save_results(output_dir, generation)
        
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"Total time: {total_time:.1f}s")
        print(f"Evaluations: {self.evaluation_count}")
        print(f"Best fitness: {self.best_fitness:.4f}")
        
        
        best_config = self._params_to_config(self.best_params)
        print(f"\nBest parameters:")
        for param, value in best_config.items():
            if param in self.param_names:
                print(f"  {param}: {value}")
        
        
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
        
        print(f"Results saved: {results_file}")
        print(f"{'='*60}")
        
        return final_results
    
    def _save_results(self, output_dir: str, generation: int):
        if not self.results_log:
            return
            
        
        log_file = os.path.join(output_dir, f'generation_{generation:03d}.json')
        with open(log_file, 'w') as f:
            json.dump({
                'generation': generation,
                'evaluations': len(self.results_log),
                'best_fitness': self.best_fitness,
                'results': self.results_log
            }, f, indent=2)

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--assets', required=True)
    parser.add_argument('--generations', type=int, default=50)
    parser.add_argument('--population', type=int, default=20)
    parser.add_argument('--output', default=None)
    
    args = parser.parse_args()
    
    
    asset_files = [f.strip() for f in args.assets.split(',')]
    missing_files = [f for f in asset_files if not os.path.exists(f)]
    if missing_files:
        print(f"Error: Asset files not found: {missing_files}")
        return 1
    
    
    if args.output is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output = f"results/cma_opt_{timestamp}"
    
    
    optimizer = CMAOptimizer(
        asset_files=asset_files,
        generations=args.generations,
        population=args.population
    )
    
    try:
        optimizer.optimize(args.output)
        return 0
    except KeyboardInterrupt:
        print("\nOptimization interrupted by user")
        return 1
    except Exception as e:
        print(f"Optimization failed: {e}")
        return 1

if __name__ == '__main__':
    exit(main())