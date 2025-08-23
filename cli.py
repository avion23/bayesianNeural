#!/usr/bin/env python3
"""
Clean CLI interface for BNN crypto trading system
Handles argument parsing, logging setup, output management
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt

from src.training import run_training, get_default_config, get_preset_config, validate_config, merge_configs
from src.logging_utils import setup_logging

def parse_asset_files(assets_arg: str) -> List[str]:
    """Parse and validate asset file arguments"""
    if not assets_arg:
        raise ValueError("No asset files specified")
    
    files = [f.strip() for f in assets_arg.split(',')]
    missing_files = [f for f in files if not os.path.exists(f)]
    
    if missing_files:
        raise FileNotFoundError(f"Asset files not found: {missing_files}")
    
    return files

def setup_output_dir(output_dir: str, experiment_name: str = None) -> str:
    """Setup output directory with timestamp"""
    if experiment_name:
        dir_name = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        dir_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    full_path = os.path.join(output_dir, dir_name)
    os.makedirs(full_path, exist_ok=True)
    return full_path

def create_training_plots(result, output_dir: str):
    """Create training plots from result"""
    history = result.history
    
    if not history.get('train_loss'):
        print("No training history to plot")
        return
    
    # Determine plot configuration based on grokking
    num_rows = 3 if result.config.get('grokking', False) else 2
    fig, axes = plt.subplots(num_rows, 2, figsize=(16, 6 * num_rows))
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    # Loss plots
    axes[0, 0].plot(epochs_range, history['train_loss'], label='Train Loss')
    axes[0, 0].plot(epochs_range, history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Correlation plots
    axes[0, 1].plot(epochs_range, history['main_correlation'], label='Main Corr')
    axes[0, 1].plot(epochs_range, history['vol_correlation'], label='Vol Corr')
    axes[0, 1].plot(epochs_range, history['combined_fitness'], label='Fitness', lw=2)
    axes[0, 1].set_title('Validation Correlations & Fitness')
    axes[0, 1].axhline(0, color='k', linestyle='--', alpha=0.5)
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Precision plots
    axes[1, 0].semilogy(epochs_range, history['main_precision'], label='Main Precision')
    axes[1, 0].semilogy(epochs_range, history['vol_precision'], label='Vol Precision')
    axes[1, 0].set_title('Learned Task Precisions')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Beta schedule
    axes[1, 1].plot(epochs_range, history['beta_values'], label='Beta Value')
    axes[1, 1].set_title('Beta Annealing Schedule')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Grokking-specific plots
    if num_rows == 3:
        # Learning rate
        axes[2, 0].semilogy(epochs_range, history['learning_rates'], label='Learning Rate')
        axes[2, 0].set_title('Learning Rate Schedule')
        axes[2, 0].legend()
        axes[2, 0].grid(True)
        
        # Grokking events
        axes[2, 1].plot(epochs_range, history['main_correlation'], 'g-', label='Main')
        axes[2, 1].plot(epochs_range, history['vol_correlation'], 'orange', label='Vol')
        
        # Mark grokking events
        for event in result.grokking_data.get('events', []):
            epoch = event['epoch']
            if event.get('main_grok', False):
                axes[2, 1].axvline(x=epoch, color='green', linestyle='--', alpha=0.7)
            if event.get('vol_grok', False):
                axes[2, 1].axvline(x=epoch, color='orange', linestyle='--', alpha=0.7)
        
        axes[2, 1].set_title('Grokking Events')
        axes[2, 1].legend()
        axes[2, 1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_plots.png'), dpi=150, bbox_inches='tight')
    plt.close()

def print_training_summary(result, output_dir: str):
    """Print training summary"""
    summary = result.summary()
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Duration: {result.duration:.1f}s ({summary['epochs']} epochs)")
    print(f"Output: {output_dir}")
    print(f"")
    print(f"Final Metrics:")
    print(f"  Main Correlation: {result.final_metrics.main_correlation:.4f}")
    print(f"  Vol Correlation:  {result.final_metrics.vol_correlation:.4f}")
    print(f"  Combined Fitness: {result.final_metrics.combined_fitness:.4f}")
    print(f"  Train Loss:       {result.final_metrics.train_loss:.4f}")
    print(f"  Val Loss:         {result.final_metrics.val_loss:.4f}")
    
    if result.config.get('grokking', False):
        print(f"")
        print(f"Grokking Analysis:")
        print(f"  Events Detected:  {len(result.grokking_data.get('events', []))}")
        print(f"  Final Phase:      {result.grokking_data.get('coordinator_status', {}).get('current_phase', 'N/A')}")
        
        for event in result.grokking_data.get('events', [])[:3]:  # Show first 3
            print(f"  Epoch {event['epoch']}: Main={event.get('main_grok', False)}, Vol={event.get('vol_grok', False)}")
    
    print(f"")
    print(f"Best Performance:")
    print(f"  Best Correlation: {summary['best_correlation']:.4f}")
    print(f"  Best Fitness:     {summary['best_fitness']:.4f}")
    print(f"{'='*60}")

def cmd_train(args):
    """Handle train command"""
    logger = setup_logging()
    
    # Parse asset files
    try:
        asset_files = parse_asset_files(args.assets)
        logger.info(f"Training on assets: {asset_files}")
    except (ValueError, FileNotFoundError) as e:
        logger.error(f"Asset file error: {e}")
        sys.exit(1)
    
    # Build configuration
    if args.preset:
        config = get_preset_config(args.preset)
        logger.info(f"Using preset: {args.preset}")
    else:
        config = get_default_config()
    
    # Override with CLI arguments
    cli_overrides = {}
    if args.epochs: cli_overrides['epochs'] = args.epochs
    if args.batch_size: cli_overrides['batch_size'] = args.batch_size
    if args.learning_rate: cli_overrides['learning_rate'] = args.learning_rate
    if args.hidden_size: cli_overrides['hidden_size'] = args.hidden_size
    if args.grokking is not None: cli_overrides['grokking'] = args.grokking
    
    config = merge_configs(config, cli_overrides)
    
    # Validate configuration
    try:
        config = validate_config(config)
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    
    # Setup output directory
    output_dir = setup_output_dir(args.output_dir, args.name)
    logger.info(f"Output directory: {output_dir}")
    
    # Log configuration
    logger.info(f"Training configuration: epochs={config['epochs']}, "
               f"hidden_size={config['hidden_size']}, grokking={config.get('grokking', False)}")
    
    # Run training
    try:
        result = run_training(config, asset_files, device=args.device)
        logger.info("Training completed successfully")
        
        # Save results
        model_path = os.path.join(output_dir, 'model.pth')
        result.save(model_path)
        logger.info(f"Model saved: {model_path}")
        
        # Create plots if requested
        if not args.no_plots:
            create_training_plots(result, output_dir)
            logger.info("Training plots created")
        
        # Print summary
        print_training_summary(result, output_dir)
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)

def cmd_optimize(args):
    """Handle optimize command - placeholder for CMA-ES integration"""
    print("CMA-ES optimization not yet implemented in new architecture")
    print(f"Would optimize on assets: {args.assets}")
    sys.exit(1)

def cmd_analyze(args):
    """Handle analyze command - placeholder"""
    print("Results analysis not yet implemented")
    sys.exit(1)

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="BNN Crypto Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s train --assets btc.csv --epochs 100
  %(prog)s train --assets btc.csv,eth.csv --grokking --preset research
  %(prog)s train --preset fast --assets data/btc.csv --name quick_test
  %(prog)s optimize --assets btc.csv,eth.csv --generations 50
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Run training')
    train_parser.add_argument('--assets', required=True, help='CSV files (comma-separated)')
    train_parser.add_argument('--preset', choices=['fast', 'research', 'grokking', 'cma_optimized'], 
                             help='Configuration preset')
    train_parser.add_argument('--epochs', type=int, help='Number of epochs')
    train_parser.add_argument('--batch-size', type=int, help='Batch size')
    train_parser.add_argument('--learning-rate', type=float, help='Learning rate')
    train_parser.add_argument('--hidden-size', type=int, help='Hidden layer size')
    train_parser.add_argument('--grokking', action='store_true', help='Enable grokking detection')
    train_parser.add_argument('--device', help='Device (mps/cpu/cuda)')
    train_parser.add_argument('--output-dir', default='results', help='Output directory')
    train_parser.add_argument('--name', help='Experiment name')
    train_parser.add_argument('--no-plots', action='store_true', help='Skip plot generation')
    train_parser.set_defaults(func=cmd_train)
    
    # Optimize command
    opt_parser = subparsers.add_parser('optimize', help='CMA-ES optimization')
    opt_parser.add_argument('--assets', required=True, help='CSV files (comma-separated)')
    opt_parser.add_argument('--generations', type=int, default=50, help='CMA-ES generations')
    opt_parser.add_argument('--population', type=int, default=20, help='Population size')
    opt_parser.add_argument('--grokking', action='store_true', help='Enable grokking in optimization')
    opt_parser.add_argument('--output-dir', default='results', help='Output directory')
    opt_parser.set_defaults(func=cmd_optimize)
    
    # Analyze command  
    analyze_parser = subparsers.add_parser('analyze', help='Analyze results')
    analyze_parser.add_argument('results_dir', help='Results directory to analyze')
    analyze_parser.set_defaults(func=cmd_analyze)
    
    # Parse and execute
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)

if __name__ == '__main__':
    main()