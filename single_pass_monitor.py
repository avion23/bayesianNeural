#!/usr/bin/env python3
"""Non-blocking live monitor for single-pass training"""
import json
import time
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import argparse
import sys
import os

# Prevent matplotlib from stealing focus
import matplotlib
try:
    matplotlib.use('TkAgg')  # Use backend that doesn't steal focus
    plt.rcParams['figure.raise_window'] = False  # Don't raise window
except ImportError:
    # Fall back to Agg backend if TkAgg not available
    matplotlib.use('Agg')
    print("⚠️  Using Agg backend - plots will be saved to files instead of displayed")

def create_single_pass_plots():
    """Create initial plot structure for single-pass training"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Single-Pass Training Monitor', fontsize=16)
    
    # Configure plots
    axes[0, 0].set_title('Loss vs Batch')
    axes[0, 0].set_xlabel('Batch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('Loss vs Dataset Progress')
    axes[0, 1].set_xlabel('Dataset Progress %')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Training Speed')
    axes[1, 0].set_xlabel('Batch')
    axes[1, 0].set_ylabel('Elapsed Time (s)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Loss Improvement')
    axes[1, 1].set_xlabel('Dataset Progress %')
    axes[1, 1].set_ylabel('Improvement %')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Handle different backends
    backend = matplotlib.get_backend()
    if backend == 'Agg':
        # Save plot to file with Agg backend
        plt.savefig('single_pass_monitor.png', dpi=100, bbox_inches='tight')
        print("📊 Plot saved to single_pass_monitor.png")
    else:
        plt.ion()  # Interactive mode
        
        # Create window without stealing focus
        manager = fig.canvas.manager
        if hasattr(manager, 'window'):
            try:
                manager.window.wm_attributes('-topmost', 0)  # Don't stay on top
            except:
                pass
        
        plt.show(block=False)  # Don't block and don't steal focus
    
    return fig, axes

def update_single_pass_plots(fig, axes, data):
    """Update plots with single-pass training data"""
    
    # Clear all axes
    for ax in axes.flat:
        ax.clear()
    
    # Reconfigure after clearing
    axes[0, 0].set_title('Loss vs Batch')
    axes[0, 0].set_xlabel('Batch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('Loss vs Dataset Progress')
    axes[0, 1].set_xlabel('Dataset Progress %')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Training Speed')
    axes[1, 0].set_xlabel('Batch')
    axes[1, 0].set_ylabel('Elapsed Time (s)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Loss Improvement')
    axes[1, 1].set_xlabel('Dataset Progress %')
    axes[1, 1].set_ylabel('Improvement %')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot data if available
    if data['batches']:
        batches = [b['batch'] for b in data['batches']]
        losses = [b['loss'] for b in data['batches']]
        times = [b['elapsed_time'] for b in data['batches']]
        progress = [b['dataset_progress'] for b in data['batches']]
        
        # Plot 1: Loss vs Batch
        axes[0, 0].plot(batches, losses, 'b-', alpha=0.7, linewidth=1)
        
        # Add recent trend line
        if len(losses) > 20:
            recent_batches = batches[-50:]
            recent_losses = losses[-50:]
            z = np.polyfit(recent_batches, recent_losses, 1)
            p = np.poly1d(z)
            axes[0, 0].plot(recent_batches, p(recent_batches), 'r--', alpha=0.8, 
                          label=f'Recent trend: {z[0]:.0f}/batch')
            axes[0, 0].legend()
        
        # Plot 2: Loss vs Dataset Progress
        axes[0, 1].plot(progress, losses, 'g-', alpha=0.7, linewidth=1)
        
        # Plot 3: Training Speed
        axes[1, 0].plot(batches, times, 'purple', alpha=0.7, linewidth=1)
        
        # Plot 4: Loss Improvement
        if len(losses) > 1:
            improvements = [(losses[0] - loss) / losses[0] * 100 for loss in losses]
            axes[1, 1].plot(progress, improvements, 'orange', alpha=0.7, linewidth=1)
            
            # Add final improvement text
            if improvements:
                final_improvement = improvements[-1]
                axes[1, 1].text(0.02, 0.98, f'Current: {final_improvement:.1f}%', 
                              transform=axes[1, 1].transAxes, fontsize=12, 
                              verticalalignment='top', bbox=dict(boxstyle='round', alpha=0.8))
    
    # Add status text
    current_batch = data.get('current_batch', 0)
    total_params = data.get('config', {}).get('total_params', 0)
    total_batches = data.get('config', {}).get('total_batches', 0)
    
    if total_batches > 0:
        progress_pct = (current_batch / total_batches) * 100
        status = f"Batch: {current_batch}/{total_batches} ({progress_pct:.1f}%) | Parameters: {total_params:,}"
    else:
        status = f"Batch: {current_batch} | Parameters: {total_params:,}"
    
    fig.suptitle(f'Single-Pass Training Monitor - {status}', fontsize=14)
    
    plt.tight_layout()
    
    # Handle different backends
    backend = matplotlib.get_backend()
    if backend == 'Agg':
        # Save updated plot to file
        plt.savefig('single_pass_monitor.png', dpi=100, bbox_inches='tight')
    else:
        # Update without stealing focus
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        
        # Ensure window doesn't steal focus
        try:
            manager = fig.canvas.manager
            if hasattr(manager, 'window'):
                manager.window.wm_attributes('-topmost', 0)
        except:
            pass

def monitor_single_pass_training(log_file='single_pass_progress.json', refresh_interval=3):
    """Monitor single-pass training progress in real-time"""
    
    print(f"🔴 Single-Pass Training Monitor Started")
    print(f"📊 Monitoring: {log_file}")
    print(f"🔄 Refresh: {refresh_interval}s")
    print(f"⏹️  Press Ctrl+C to stop")
    
    fig, axes = create_single_pass_plots()
    
    try:
        while True:
            try:
                # Read current progress
                with open(log_file, 'r') as f:
                    data = json.load(f)
                
                # Update plots
                update_single_pass_plots(fig, axes, data)
                
                # Show current status
                current_time = datetime.now().strftime("%H:%M:%S")
                current_batch = data.get('current_batch', 0)
                
                if data['batches']:
                    last_batch = data['batches'][-1]
                    last_loss = last_batch['loss']
                    dataset_progress = last_batch['dataset_progress']
                    print(f"[{current_time}] Batch {current_batch}: loss={last_loss:.2e}, progress={dataset_progress:.1f}%")
                
                # Wait before next update
                time.sleep(refresh_interval)
                
            except FileNotFoundError:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for {log_file}...")
                time.sleep(refresh_interval)
                
            except json.JSONDecodeError:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] JSON incomplete, retrying...")
                time.sleep(1)
                
            except KeyboardInterrupt:
                raise
                
    except KeyboardInterrupt:
        print("\n⏹️  Single-pass monitor stopped")
        plt.close(fig)
        return

def main():
    """Main monitor function"""
    parser = argparse.ArgumentParser(description='Single-Pass Training Monitor')
    parser.add_argument('--log', default='single_pass_progress.json', help='JSON log file to monitor')
    parser.add_argument('--refresh', type=float, default=3.0, help='Refresh interval in seconds')
    
    args = parser.parse_args()
    
    # Check if training is likely running
    if not os.path.exists(args.log):
        print(f"⚠️  Warning: {args.log} not found. Start single-pass training first.")
        print("   Training command: python train_single_pass.py --csv btc_training_fixed.csv ...")
        return
    
    monitor_single_pass_training(args.log, args.refresh)

if __name__ == "__main__":
    main()