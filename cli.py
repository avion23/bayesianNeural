#!/usr/bin/env python3
"""
Clean CLI interface for BNN crypto trading system
Handles argument parsing, logging setup, output management
"""

import argparse
import os
import sys
from datetime import datetime

from src.training import run_training, get_default_config, get_preset_config, validate_config, merge_configs
from src.logging_utils import setup_logging, get_logger

def parse_asset_files(assets_arg: str):
    """Parse and validate asset file arguments"""
    if not assets_arg:
        raise ValueError("No asset files specified")
    
    files = [f.strip() for f in assets_arg.split(',')]
    missing_files = [f for f in files if not os.path.exists(f)]
    
    if missing_files:
        raise FileNotFoundError(f"Asset files not found: {missing_files}")
    
    return files

def setup_output_dir(output_dir: str, experiment_name: str = None):
    """Setup output directory with timestamp"""
    if experiment_name:
        dir_name = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        dir_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    full_path = os.path.join(output_dir, dir_name)
    os.makedirs(full_path, exist_ok=True)
    return full_path

def print_training_summary(result, output_dir: str):
    """Print training summary"""
    summary = result.summary()
    
    metrics = {
        'duration': f"{result.duration:.1f}s ({summary['epochs']} epochs)",
        'output_dir': output_dir,
        'final_metrics': {
            'main_correlation': result.final_metrics.main_correlation,
            'vol_correlation': result.final_metrics.vol_correlation,
            'combined_fitness': result.final_metrics.combined_fitness,
            'train_loss': result.final_metrics.train_loss,
            'val_loss': result.final_metrics.val_loss
        },
        'best_performance': {
            'best_correlation': summary['best_correlation'],
            'best_fitness': summary['best_fitness']
        }
    }
    return metrics

def cmd_train(args):
    """Handle train command"""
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
    if args.epochs: cli_overrides['epochs'] = args.epochs
    if args.batch_size: cli_overrides['batch_size'] = args.batch_size
    if args.learning_rate: cli_overrides['learning_rate'] = args.learning_rate
    if args.hidden_size: cli_overrides['hidden_size'] = args.hidden_size
    
    config = merge_configs(config, cli_overrides)
    
    try:
        config = validate_config(config)
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    
    output_dir = setup_output_dir(args.output_dir, args.name)
    logger.info(f"Output directory: {output_dir}")
    
    logger.info(f"Training configuration: epochs={config['epochs']}, "
               f"hidden_size={config['hidden_size']}")
    
    try:
        result = run_training(config, asset_files, device=args.device)
        logger.info("Training completed successfully")
        
        model_path = os.path.join(output_dir, 'model.pth')
        result.save(model_path)
        logger.info(f"Model saved: {model_path}")
        
        # Plots generation removed
        
        metrics = print_training_summary(result, output_dir)
        logger.info(f"Training metrics: {metrics}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)

def cmd_optimize(args):
    """Handle optimize command using CMA-ES"""
    import subprocess
    
    logger = get_logger()
    
    cmd = [
        'python', 'scripts/cma_optimize.py',
        '--assets', args.assets
    ]
    
    if hasattr(args, 'generations') and args.generations:
        cmd.extend(['--generations', str(args.generations)])
    if hasattr(args, 'population') and args.population:
        cmd.extend(['--population', str(args.population)])
    if hasattr(args, 'output_dir') and args.output_dir:
        cmd.extend(['--output-dir', args.output_dir])
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info("Optimization completed successfully")
        logger.debug(f"Optimization stdout: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Optimization failed: {e}")
        logger.error(f"Stderr: {e.stderr}")
        sys.exit(1)
    except FileNotFoundError:
        logger.error("CMA optimization script not found. Please check scripts/cma_optimize.py exists.")
        sys.exit(1)

def cmd_analyze(args):
    """Handle analyze command - placeholder"""
    sys.exit(1)

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="BNN Crypto Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s train --assets btc.csv --epochs 100
  %(prog)s train --assets btc.csv,eth.csv --preset research
  %(prog)s train --preset fast --assets data/btc.csv --name quick_test
  %(prog)s optimize --assets btc.csv,eth.csv --generations 50
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    train_parser = subparsers.add_parser('train', help='Run training')
    train_parser.add_argument('--assets', required=True, help='CSV files (comma-separated)')
    train_parser.add_argument('--preset', choices=['fast', 'research', 'cma_optimized'], 
                             help='Configuration preset')
    train_parser.add_argument('--epochs', type=int, help='Number of epochs')
    train_parser.add_argument('--batch-size', type=int, help='Batch size')
    train_parser.add_argument('--learning-rate', type=float, help='Learning rate')
    train_parser.add_argument('--hidden-size', type=int, help='Hidden layer size')
    train_parser.add_argument('--device', help='Device (mps/cpu/cuda)')
    train_parser.add_argument('--output-dir', default='results', help='Output directory')
    train_parser.add_argument('--name', help='Experiment name')
    train_parser.set_defaults(func=cmd_train)
    
    opt_parser = subparsers.add_parser('optimize', help='CMA-ES optimization')
    opt_parser.add_argument('--assets', required=True, help='CSV files (comma-separated)')
    opt_parser.add_argument('--generations', type=int, default=50, help='CMA-ES generations')
    opt_parser.add_argument('--population', type=int, default=20, help='Population size')
    opt_parser.add_argument('--output-dir', default='results', help='Output directory')
    opt_parser.set_defaults(func=cmd_optimize)
    
    analyze_parser = subparsers.add_parser('analyze', help='Analyze results')
    analyze_parser.add_argument('results_dir', help='Results directory to analyze')
    analyze_parser.set_defaults(func=cmd_analyze)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)

if __name__ == '__main__':
    main()