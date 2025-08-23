#!/usr/bin/env python3
"""
CMA-ES optimization orchestration - uses core training functions
Pure orchestration layer that calls run_training() for each evaluation
"""

import argparse
import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple
import cma
import numpy as np

from src.training import run_training, get_default_config, validate_config

class CMAOptimizer:
    """CMA-ES optimizer for BNN hyperparameters"""
    
    def __init__(self, asset_files: List[str], generations: int = 50, 
                 population: int = 20, grokking: bool = False):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population
        self.grokking = grokking
        
        # Parameter bounds and initial values
        self.param_bounds = {
            'learning_rate': (0.0003, 0.005),
            'gamma': (0.994, 0.999),
            'horizon': (500, 2000),
            'hidden_size': (64, 512),
            'batch_size': (32, 256),
            'vol_weight': (0.05, 0.5),
        }
        
        self.param_names = list(self.param_bounds.keys())
        
        # CMA-ES setup
        self.x0 = self._get_initial_params()
        self.sigma0 = 0.3
        
        # Results tracking
        self.evaluation_count = 0
        self.best_fitness = -float('inf')
        self.best_params = None
        self.results_log = []
    
    def _get_initial_params(self) -> List[float]:
        """Get initial parameter vector (normalized to [0,1])"""
        base_config = get_default_config()
        
        # Extract current values and normalize
        x0 = []
        for param in self.param_names:
            current_val = base_config.get(param, (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2)
            low, high = self.param_bounds[param]
            normalized = (current_val - low) / (high - low)
            x0.append(np.clip(normalized, 0, 1))
        
        return x0
    
    def _params_to_config(self, normalized_params: List[float]) -> Dict[str, Any]:
        """Convert normalized parameter vector to training config"""
        config = get_default_config()
        
        # Denormalize parameters
        for i, param_name in enumerate(self.param_names):
            low, high = self.param_bounds[param_name]
            denormalized = low + normalized_params[i] * (high - low)
            
            # Apply type conversion
            if param_name in ['horizon', 'hidden_size', 'batch_size']:
                config[param_name] = int(round(denormalized))
            else:
                config[param_name] = float(denormalized)
        
        # Set grokking flag
        config['grokking'] = self.grokking
        
        # Reduce epochs for optimization (faster evaluation)
        config['epochs'] = 50 if not self.grokking else 100
        
        return config
    
    def objective(self, normalized_params: List[float]) -> float:
        """Objective function for CMA-ES (minimization)"""
        self.evaluation_count += 1
        
        try:
            # Convert to config
            config = self._params_to_config(normalized_params)
            config = validate_config(config)
            
            print(f"Evaluation {self.evaluation_count}: "
                  f"lr={config['learning_rate']:.5f}, "
                  f"gamma={config['gamma']:.4f}, "
                  f"hidden={config['hidden_size']}, "
                  f"horizon={config['horizon']}")
            
            # Run training
            result = run_training(config, self.asset_files)
            
            # Extract fitness (maximize correlation)
            fitness = result.final_metrics.combined_fitness
            
            # Log result
            self.results_log.append({
                'evaluation': self.evaluation_count,
                'params': dict(zip(self.param_names, normalized_params)),
                'config': config,
                'fitness': fitness,
                'main_correlation': result.final_metrics.main_correlation,
                'vol_correlation': result.final_metrics.vol_correlation,
                'duration': result.duration
            })
            
            # Track best
            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_params = normalized_params.copy()
                print(f"    New best fitness: {fitness:.4f}")
            else:
                print(f"    Fitness: {fitness:.4f}")
            
            # CMA-ES minimizes, so return negative fitness
            return -fitness
            
        except Exception as e:
            print(f"    Evaluation failed: {e}")
            # Return large positive value (bad fitness for minimization)
            return 10.0
    
    def optimize(self, output_dir: str = "results/cma_optimization"):
        """Run CMA-ES optimization"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Starting CMA-ES optimization")
        print(f"Assets: {self.asset_files}")
        print(f"Generations: {self.generations}, Population: {self.population}")
        print(f"Grokking: {self.grokking}")
        print(f"Output: {output_dir}")
        print(f"Parameter space: {self.param_names}")
        print("-" * 60)
        
        # Initialize CMA-ES
        es = cma.CMAEvolutionStrategy(self.x0, self.sigma0, {
            'popsize': self.population,
            'maxiter': self.generations,
            'bounds': [0, 1],  # Normalized bounds
            'verbose': 1
        })
        
        start_time = time.time()
        generation = 0
        
        # Optimization loop
        while not es.stop():
            generation += 1
            print(f"\nGeneration {generation}/{self.generations}")
            
            # Get candidate solutions
            solutions = es.ask()
            
            # Evaluate all solutions
            fitnesses = []
            for solution in solutions:
                fitness = self.objective(solution)
                fitnesses.append(fitness)
            
            # Update CMA-ES
            es.tell(solutions, fitnesses)
            
            # Log generation summary
            gen_best = min(fitnesses)  # CMA minimizes
            gen_mean = np.mean(fitnesses)
            print(f"Generation {generation} summary: best={-gen_best:.4f}, mean={-gen_mean:.4f}")
            
            # Save intermediate results
            self._save_results(output_dir, generation)
        
        # Final results
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"Total time: {total_time:.1f}s")
        print(f"Evaluations: {self.evaluation_count}")
        print(f"Best fitness: {self.best_fitness:.4f}")
        
        # Convert best params back to config
        best_config = self._params_to_config(self.best_params)
        print(f"\nBest parameters:")
        for param, value in best_config.items():
            if param in self.param_names:
                print(f"  {param}: {value}")
        
        # Save final results
        final_results = {
            'best_fitness': self.best_fitness,
            'best_params': dict(zip(self.param_names, self.best_params)),
            'best_config': best_config,
            'total_evaluations': self.evaluation_count,
            'total_time': total_time,
            'asset_files': self.asset_files,
            'grokking_enabled': self.grokking,
            'all_results': self.results_log
        }
        
        results_file = os.path.join(output_dir, 'optimization_results.json')
        with open(results_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        print(f"Results saved: {results_file}")
        print(f"{'='*60}")
        
        return final_results
    
    def _save_results(self, output_dir: str, generation: int):
        """Save intermediate results"""
        if not self.results_log:
            return
            
        # Save current log
        log_file = os.path.join(output_dir, f'generation_{generation:03d}.json')
        with open(log_file, 'w') as f:
            json.dump({
                'generation': generation,
                'evaluations': len(self.results_log),
                'best_fitness': self.best_fitness,
                'results': self.results_log
            }, f, indent=2)

def main():
    """CLI interface for CMA-ES optimization"""
    parser = argparse.ArgumentParser(
        description="CMA-ES Hyperparameter Optimization for BNN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --assets btc.csv --generations 30
  %(prog)s --assets btc.csv,eth.csv --generations 50 --grokking
  %(prog)s --assets data/btc.csv --population 15 --output results/opt1
        """
    )
    
    parser.add_argument('--assets', required=True, 
                       help='CSV files (comma-separated)')
    parser.add_argument('--generations', type=int, default=50,
                       help='Number of CMA-ES generations')
    parser.add_argument('--population', type=int, default=20,
                       help='Population size per generation')
    parser.add_argument('--grokking', action='store_true',
                       help='Enable grokking detection in training')
    parser.add_argument('--output', default=None,
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Parse asset files
    asset_files = [f.strip() for f in args.assets.split(',')]
    missing_files = [f for f in asset_files if not os.path.exists(f)]
    if missing_files:
        print(f"Error: Asset files not found: {missing_files}")
        return 1
    
    # Setup output directory
    if args.output is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        grok_suffix = "_grok" if args.grokking else ""
        args.output = f"results/cma_opt_{timestamp}{grok_suffix}"
    
    # Create optimizer and run
    optimizer = CMAOptimizer(
        asset_files=asset_files,
        generations=args.generations,
        population=args.population,
        grokking=args.grokking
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