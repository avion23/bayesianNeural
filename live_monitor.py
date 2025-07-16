#!/usr/bin/env python3
"""Non-blocking live training monitor - reads JSON and updates plots in real-time"""
import json
import time
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import argparse
import sys
import os

def create_live_plots():
    """Create initial plot structure"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Live Training Monitor', fontsize=16)
    
    # Configure plots
    axes[0, 0].set_title('Training Progress')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('Training Improvement')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Improvement %')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Batch Loss (Live)')
    axes[1, 0].set_xlabel('Batch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Training Speed')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Time (s)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.ion()  # Interactive mode
    plt.show(block=False)  # Don't block and don't steal focus
    
    return fig, axes

def update_plots(fig, axes, data):
    """Update all plots with new data"""
    
    # Clear all axes
    for ax in axes.flat:
        ax.clear()
    
    # Reconfigure after clearing
    axes[0, 0].set_title('Training Progress')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 1: Training Progress
    if data['epochs']:
        epochs = [e['epoch'] for e in data['epochs']]
        train_losses = [e['train_loss'] for e in data['epochs']]
        val_losses = [e['val_loss'] for e in data['epochs']]
        
        axes[0, 0].plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        axes[0, 0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        axes[0, 0].legend()
        
        # Plot 2: Improvement
        if len(train_losses) > 1:
            improvements = [(train_losses[0] - loss) / train_losses[0] * 100 for loss in train_losses]
            axes[0, 1].set_title('Training Improvement')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Improvement %')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].plot(epochs, improvements, 'g-', label='Improvement %', linewidth=2)
            axes[0, 1].legend()
        
        # Plot 4: Epoch timing
        epoch_times = [e['epoch_time'] for e in data['epochs']]
        axes[1, 1].set_title('Training Speed')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Time (s)')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].plot(epochs, epoch_times, 'orange', label='Epoch Time', linewidth=2)
        axes[1, 1].legend()
    
    # Plot 3: Live batch losses (last 100 batches)
    if data['batches']:
        train_batches = [b for b in data['batches'] if b['is_train']][-100:]  # Last 100 training batches
        if train_batches:
            batch_indices = list(range(len(train_batches)))
            batch_losses = [b['loss'] for b in train_batches]
            
            axes[1, 0].set_title('Recent Batch Losses')
            axes[1, 0].set_xlabel('Recent Batches')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].plot(batch_indices, batch_losses, 'purple', alpha=0.7, linewidth=1)
            
            # Add trend line
            if len(batch_losses) > 10:
                z = np.polyfit(batch_indices, batch_losses, 1)
                p = np.poly1d(z)
                axes[1, 0].plot(batch_indices, p(batch_indices), 'r--', alpha=0.8, label=f'Trend: {z[0]:.0f}/batch')
                axes[1, 0].legend()
    
    # Add status text
    current_epoch = data.get('current_epoch', 0)
    total_params = data.get('config', {}).get('total_params', 0)
    
    status = f"Epoch: {current_epoch} | Parameters: {total_params:,}"
    fig.suptitle(f'Live Training Monitor - {status}', fontsize=14)
    
    plt.tight_layout()
    fig.canvas.draw_idle()  # Update without stealing focus
    fig.canvas.flush_events()  # Process events without blocking

def monitor_training(log_file='training_progress.json', refresh_interval=5):
    """Monitor training progress in real-time"""
    
    print(f"🔴 Live Training Monitor Started")
    print(f"📊 Monitoring: {log_file}")
    print(f"🔄 Refresh: {refresh_interval}s")
    print(f"⏹️  Press Ctrl+C to stop")
    
    fig, axes = create_live_plots()
    
    try:
        while True:
            try:
                # Read current progress
                with open(log_file, 'r') as f:
                    data = json.load(f)
                
                # Update plots
                update_plots(fig, axes, data)
                
                # Show current status
                current_time = datetime.now().strftime("%H:%M:%S")
                current_epoch = data.get('current_epoch', 0)
                
                if data['epochs']:
                    last_epoch = data['epochs'][-1]
                    train_loss = last_epoch['train_loss']
                    val_loss = last_epoch['val_loss']
                    print(f"[{current_time}] Epoch {current_epoch}: train={train_loss:.2e}, val={val_loss:.2e}")
                
                # Wait before next update
                time.sleep(refresh_interval)
                
            except FileNotFoundError:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for {log_file}...")
                time.sleep(refresh_interval)
                
            except json.JSONDecodeError:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] JSON incomplete, retrying...")
                time.sleep(1)
                
    except KeyboardInterrupt:
        print("\n⏹️  Live monitor stopped")
        plt.close(fig)
        return

def main():
    """Main monitor function"""
    parser = argparse.ArgumentParser(description='Live Training Monitor')
    parser.add_argument('--log', default='training_progress.json', help='JSON log file to monitor')
    parser.add_argument('--refresh', type=float, default=5.0, help='Refresh interval in seconds')
    
    args = parser.parse_args()
    
    # Check if training is likely running
    if not os.path.exists(args.log):
        print(f"⚠️  Warning: {args.log} not found. Start training first.")
        print("   Training command: python train_instrumented.py --csv btc_training_fixed.csv ...")
        return
    
    monitor_training(args.log, args.refresh)

if __name__ == "__main__":
    main()