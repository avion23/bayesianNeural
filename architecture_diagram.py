#!/usr/bin/env python3
"""
Generate architecture diagram for the BNN cryptocurrency prediction system
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np

# Set up the figure
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# Colors
data_color = '#E8F4FD'
preprocess_color = '#FFF2CC'
model_color = '#D5E8D4'
output_color = '#F8CECC'
text_color = '#333333'

# Title
ax.text(7, 9.5, 'BNN Cryptocurrency Prediction Architecture', 
        fontsize=18, fontweight='bold', ha='center')

# 1. Raw Data
raw_box = FancyBboxPatch((0.5, 7.5), 2.5, 1, 
                        boxstyle="round,pad=0.1", 
                        facecolor=data_color, 
                        edgecolor='black', linewidth=1)
ax.add_patch(raw_box)
ax.text(1.75, 8.2, 'Raw OHLCV Data', fontsize=11, fontweight='bold', ha='center')
ax.text(1.75, 7.9, 'BTC, ETH, DOGE, BNB', fontsize=9, ha='center')
ax.text(1.75, 7.7, '1-minute candles', fontsize=9, ha='center')

# 2. Preprocessing
preprocess_box = FancyBboxPatch((4, 7.5), 3, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=preprocess_color, 
                               edgecolor='black', linewidth=1)
ax.add_patch(preprocess_box)
ax.text(5.5, 8.2, 'BitcoinPreprocessor', fontsize=11, fontweight='bold', ha='center')
ax.text(5.5, 7.9, 'Log returns computation', fontsize=9, ha='center')
ax.text(5.5, 7.7, 'Normalization (IQR-based)', fontsize=9, ha='center')

# 3. Dataset Creation
dataset_box = FancyBboxPatch((8.5, 7.5), 2.5, 1, 
                            boxstyle="round,pad=0.1", 
                            facecolor=preprocess_color, 
                            edgecolor='black', linewidth=1)
ax.add_patch(dataset_box)
ax.text(9.75, 8.2, 'SinglePassDataset', fontsize=11, fontweight='bold', ha='center')
ax.text(9.75, 7.9, 'Windowing', fontsize=9, ha='center')
ax.text(9.75, 7.7, 'Stride sampling', fontsize=9, ha='center')

# 4. Input Window
input_box = FancyBboxPatch((2, 5.5), 3, 1.2, 
                          boxstyle="round,pad=0.1", 
                          facecolor=data_color, 
                          edgecolor='black', linewidth=1)
ax.add_patch(input_box)
ax.text(3.5, 6.4, 'Input Window', fontsize=11, fontweight='bold', ha='center')
ax.text(3.5, 6.1, 'Price Returns Sequence', fontsize=10, ha='center')
ax.text(3.5, 5.9, f'Shape: [batch_size, window_size]', fontsize=9, ha='center', style='italic')
ax.text(3.5, 5.7, f'Default: [256, 256]', fontsize=9, ha='center', style='italic')

# 5. Target (Delayed Rewards)
target_box = FancyBboxPatch((9, 5.5), 3, 1.2, 
                           boxstyle="round,pad=0.1", 
                           facecolor=output_color, 
                           edgecolor='black', linewidth=1)
ax.add_patch(target_box)
ax.text(10.5, 6.4, 'Delayed Rewards Target', fontsize=11, fontweight='bold', ha='center')
ax.text(10.5, 6.1, 'γ-discounted future returns', fontsize=10, ha='center')
ax.text(10.5, 5.9, f'Horizon: 1106 minutes', fontsize=9, ha='center', style='italic')
ax.text(10.5, 5.7, f'γ = 0.9954', fontsize=9, ha='center', style='italic')

# 6. BNN Architecture
model_main_box = FancyBboxPatch((3, 2.5), 6, 2.5, 
                               boxstyle="round,pad=0.15", 
                               facecolor=model_color, 
                               edgecolor='black', linewidth=2)
ax.add_patch(model_main_box)
ax.text(6, 4.7, 'Bayesian Neural Network (BNN)', fontsize=12, fontweight='bold', ha='center')

# Input layer
input_layer = FancyBboxPatch((3.5, 4.2), 1.2, 0.4, 
                            boxstyle="round,pad=0.05", 
                            facecolor='white', 
                            edgecolor='black', linewidth=1)
ax.add_patch(input_layer)
ax.text(4.1, 4.4, 'Input', fontsize=9, ha='center')
ax.text(4.1, 4.3, '256 dims', fontsize=8, ha='center', style='italic')

# Hidden layer 1
hidden1 = FancyBboxPatch((5.2, 4.2), 1.2, 0.4, 
                        boxstyle="round,pad=0.05", 
                        facecolor='white', 
                        edgecolor='black', linewidth=1)
ax.add_patch(hidden1)
ax.text(5.8, 4.4, 'VariationalLayer', fontsize=9, ha='center')
ax.text(5.8, 4.3, '307 dims', fontsize=8, ha='center', style='italic')

# Hidden layer 2
hidden2 = FancyBboxPatch((6.9, 4.2), 1.2, 0.4, 
                        boxstyle="round,pad=0.05", 
                        facecolor='white', 
                        edgecolor='black', linewidth=1)
ax.add_patch(hidden2)
ax.text(7.5, 4.4, 'VariationalLayer', fontsize=9, ha='center')
ax.text(7.5, 4.3, '153 dims', fontsize=8, ha='center', style='italic')

# Output layer
output_layer = FancyBboxPatch((8.6, 4.2), 1.2, 0.4, 
                             boxstyle="round,pad=0.05", 
                             facecolor='white', 
                             edgecolor='black', linewidth=1)
ax.add_patch(output_layer)
ax.text(9.2, 4.4, 'Output', fontsize=9, ha='center')
ax.text(9.2, 4.3, '2 dims', fontsize=8, ha='center', style='italic')

# Variational details
ax.text(6, 3.7, 'Each VariationalLayer learns:', fontsize=10, ha='center', style='italic')
ax.text(6, 3.5, '• Weight means (μ_w) and log-variances (log σ²_w)', fontsize=9, ha='center')
ax.text(6, 3.3, '• Bias means (μ_b) and log-variances (log σ²_b)', fontsize=9, ha='center')
ax.text(6, 3.1, '• KL divergence from prior N(0, prior_std²)', fontsize=9, ha='center')

# Activation
ax.text(6, 2.8, 'Activation: LeakyReLU (negative_slope=0.01)', fontsize=9, ha='center', style='italic')

# 7. Loss Components
loss_box = FancyBboxPatch((1, 0.5), 4.5, 1.5, 
                         boxstyle="round,pad=0.1", 
                         facecolor=output_color, 
                         edgecolor='black', linewidth=1)
ax.add_patch(loss_box)
ax.text(3.25, 1.7, 'Loss Function', fontsize=11, fontweight='bold', ha='center')
ax.text(3.25, 1.5, 'Gaussian Likelihood:', fontsize=10, ha='center')
ax.text(3.25, 1.3, 'L_main = -log p(y|μ,σ²)', fontsize=9, ha='center', family='monospace')
ax.text(3.25, 1.1, 'L_total = L_main + β·KL/N', fontsize=9, ha='center', family='monospace')
ax.text(3.25, 0.9, 'β schedule: linear warmup', fontsize=9, ha='center', style='italic')
ax.text(3.25, 0.7, 'KL: Bayesian regularization', fontsize=9, ha='center', style='italic')

# 8. Optimization Details
opt_box = FancyBboxPatch((8.5, 0.5), 4.5, 1.5, 
                        boxstyle="round,pad=0.1", 
                        facecolor='#E1D5E7', 
                        edgecolor='black', linewidth=1)
ax.add_patch(opt_box)
ax.text(10.75, 1.7, 'CMA-ES Hyperparameter Optimization', fontsize=11, fontweight='bold', ha='center')
ax.text(10.75, 1.5, 'Tightened Bounds (6D search):', fontsize=10, ha='center')
ax.text(10.75, 1.3, 'learning_rate: [0.0025, 0.0040]', fontsize=9, ha='center', family='monospace')
ax.text(10.75, 1.1, 'hidden_size: [256, 384]', fontsize=9, ha='center', family='monospace')
ax.text(10.75, 0.9, 'window_size: [200, 320]', fontsize=9, ha='center', family='monospace')
ax.text(10.75, 0.7, 'Performance: ~7-12% correlation', fontsize=9, ha='center', style='italic')

# Arrows
# Data flow
arrow1 = ConnectionPatch((3, 8), (4, 8), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow1)

arrow2 = ConnectionPatch((7, 8), (8.5, 8), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow2)

arrow3 = ConnectionPatch((5.5, 7.5), (3.5, 6.7), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow3)

arrow4 = ConnectionPatch((9.75, 7.5), (10.5, 6.7), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow4)

arrow5 = ConnectionPatch((3.5, 5.5), (4.1, 4.6), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow5)

# BNN internal arrows
for i in range(3):
    x_start = 4.7 + i * 1.7
    x_end = 5.2 + i * 1.7
    arrow = ConnectionPatch((x_start, 4.4), (x_end, 4.4), "data", "data", 
                           arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=15)
    ax.add_artist(arrow)

# Output arrows
arrow6 = ConnectionPatch((6, 2.5), (3.25, 2.0), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow6)

arrow7 = ConnectionPatch((6, 2.5), (10.75, 2.0), "data", "data", 
                        arrowstyle="->", shrinkA=0, shrinkB=0, mutation_scale=20)
ax.add_artist(arrow7)

plt.tight_layout()
plt.savefig('/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/architecture_diagram.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/architecture_diagram.pdf', 
            bbox_inches='tight', facecolor='white')

print("Architecture diagram saved as:")
print("- architecture_diagram.png (300 DPI)")
print("- architecture_diagram.pdf (vector)")