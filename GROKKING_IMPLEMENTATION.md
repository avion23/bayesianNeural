# Grokking Mechanisms for BNN Cryptocurrency Trading System

## Overview

This implementation adds comprehensive grokking capabilities to your Bayesian Neural Network (BNN) cryptocurrency trading system, based on recent grokking research. The system now supports extended training beyond typical convergence points to capture delayed generalization improvements.

## Key Features Implemented

### 1. Extended Training Configuration
- **Epochs**: Increased from 35 to 250+ epochs to enable grokking transitions
- **Enhanced Patience**: Plateau-aware early stopping with 35 epoch patience
- **Minimum Epochs**: 50 epochs minimum before early stopping consideration
- **Grokking Beta Schedule**: Multi-phase KL annealing optimized for extended training

### 2. Plateau Detection System (`PlateauDetector`)
- Detects performance plateaus using sliding window statistics
- Configurable plateau threshold (0.001-0.005 correlation std)
- Identifies sudden improvements after plateau periods
- Window size: 12-15 epochs for robust detection

### 3. Grokking Detection (`GrokkingTracker`)
- **Multi-task tracking**: Separate detection for main and volatility tasks
- **Sudden improvement detection**: Identifies >0.01-0.02 correlation jumps
- **Plateau-to-grok transitions**: Detects improvements following plateaus
- **Event logging**: Comprehensive tracking of all grokking events

### 4. Multi-Task Grokking Coordination (`MultiTaskGrokkingCoordinator`)
- **Sequential grokking**: Prioritizes main task grokking first
- **Dynamic task weighting**: Adjusts loss weights based on grokking status
- **Phase management**: Three phases - main_focus, vol_focus, balanced
- **Switch delay**: 10-12 epoch delay before switching task focus

### 5. Extended Beta Schedule
- **Three-phase annealing**: 
  - Phase 1 (0-60%): Standard annealing
  - Phase 2 (60-85%): Slow plateau for grokking window
  - Phase 3 (85-100%): Final annealing to maximum
- **Reduced peak beta**: 0.05-0.08 instead of 0.1 for extended training
- **Shorter warmup**: 30% instead of 50% for longer annealing window

### 6. Comprehensive Metrics Logging (`GrokkingMetricsLogger`)
- **Epoch-level tracking**: All metrics with timestamps
- **Grokking event logging**: Detailed event information
- **Pattern analysis**: Automatic identification of improvements and plateaus
- **JSON export**: Complete training history for analysis
- **Summary reports**: Human-readable training summaries

## File Structure

```
delayedRewards/
├── train_grokking.py              # Main grokking-enabled training script
├── test_grokking.py              # Test script for grokking mechanisms  
├── src/utils.py                  # Enhanced with grokking utilities
├── train.py                      # Original training (updated for compatibility)
└── results/
    ├── checkpoints/
    │   └── grokking_multitask_bnn_model.pth
    └── grokking_metrics.json     # Comprehensive training logs
```

## Usage

### Basic Grokking Training
```python
python train_grokking.py
```

### Test Grokking Mechanisms
```python
python test_grokking.py
```

### Configuration Options

Key parameters in `train_grokking.py`:

```python
config = {
    'epochs': 250,              # Extended epochs for grokking
    'grokking_mode': True,      # Enable grokking beta schedule
    'patience_limit': 35,       # Increased patience
    'min_epochs': 50,           # Minimum before early stopping
    'plateau_patience': 25,     # Continue through plateaus
}
```

## Expected Grokking Behavior

### Phase 1: Initial Learning (Epochs 0-60%)
- Standard loss decrease and correlation improvement
- Beta increases from 0.01 to ~0.4
- Main task focus (80% weight, 20% volatility)

### Phase 2: Plateau Phase (Epochs 60-85%) 
- Performance appears to plateau
- Beta remains relatively stable (~0.4)
- Continued training despite apparent convergence
- Potential grokking window opens

### Phase 3: Grokking Transition (Variable timing)
- Sudden correlation improvements (>0.015 jump)
- Main task typically groks first
- Task weighting shifts based on grokking status
- Volatility task may grok independently

### Phase 4: Post-Grokking (Final 15%)
- Fine-tuning of grokked representations
- Beta completes annealing to maximum
- Balanced task weighting after both tasks grok

## Monitoring Grokking

The system provides rich monitoring:

### Console Output
```
Epoch 156/250 (45.2s) 🏔️
  Train: Loss=0.0234, Vol=0.0156
  Val:   Loss=0.0245, Vol=0.0167  
  Corr:  Main=0.3245, Vol=0.2156, Combined=0.2854
  Weights: Main=0.8, Vol=0.2, Beta=0.0456, LR=3.45e-04
  Status:  | Groks: M:False, V:False | Phase: main_focus

🚀 Main task grokking detected at epoch 178!
🔄 Training phase changed: main_focus → vol_focus at epoch 190
```

### Grokking Events
```python
{
  'epoch': 178,
  'main_grok': True,
  'vol_grok': False, 
  'combined_grok': True,
  'main_corr': 0.4123,
  'vol_corr': 0.2456,
  'combined_fitness': 0.3678
}
```

### Training Summary
```
🧠 GROKKING TRAINING SUMMARY
============================================================
Total epochs: 198
Grokking events: 3
Phase transitions: 2

📈 Performance Evolution:
  Main correlation: 0.1234 → 0.4567 (max: 0.4678)
  Vol correlation:  0.0789 → 0.2345 (max: 0.2456) 
  Combined fitness: 0.1098 → 0.3876 (max: 0.3912)

🚀 Main Task Major Improvements: 2
  Epoch 178: 0.3245 → 0.4123 (+0.0878)
  Epoch 205: 0.4156 → 0.4567 (+0.0411)

⏸️ Plateau Periods: 3
  Epochs 145-177 (32 epochs, avg: 0.3234)
```

## Implementation Details

### Plateau Detection Algorithm
```python
def is_plateau(self):
    if len(self.history) < self.window_size:
        return False
    recent = self.history[-self.window_size:]
    return (np.std(recent) < self.plateau_threshold and 
            len(set([round(x, 4) for x in recent])) <= 3)
```

### Grokking Detection Algorithm  
```python
def detect_grokking(self):
    current_window = self.history[-self.window_size:]
    previous_window = self.history[-2*self.window_size:-self.window_size]
    
    improvement = np.mean(current_window) - np.mean(previous_window)
    prev_plateau = np.std(previous_window) < self.plateau_threshold
    current_improving = improvement > self.grok_threshold
    
    return prev_plateau and current_improving
```

### Multi-Task Coordination
```python
def get_task_weights(self):
    if self.current_phase == "main_focus":
        return 0.8, 0.2  # Emphasize main task
    elif self.current_phase == "vol_focus": 
        return 0.4, 0.6  # Emphasize volatility
    else:  # balanced
        return 0.6, 0.4  # Balanced weighting
```

## Expected Performance Improvements

Based on grokking research, you should expect:

1. **Extended Learning**: Continued improvement beyond traditional convergence
2. **Sudden Jumps**: Discrete improvements in correlation (0.01-0.03 increases)
3. **Task Sequencing**: Main task groks first, then volatility task follows
4. **Plateau Patience**: System continues training through apparent plateaus
5. **Better Generalization**: Improved out-of-sample performance after grokking

## Comparison with Original System

| Aspect | Original | Grokking-Enabled |
|--------|----------|------------------|
| Epochs | 35 | 250+ |
| Patience | 12 | 35 |
| Beta Schedule | Linear/Sigmoid | Multi-phase |
| Early Stopping | Standard | Plateau-aware |
| Task Coordination | Fixed weights | Dynamic coordination |
| Monitoring | Basic | Comprehensive |
| Plateau Handling | Stop training | Continue training |

## Advanced Configuration

For different scenarios, adjust these parameters:

### Conservative Grokking (shorter training)
```python
config.update({
    'epochs': 150,
    'plateau_patience': 20,
    'min_epochs': 40
})
```

### Aggressive Grokking (maximum exploration)
```python  
config.update({
    'epochs': 400,
    'plateau_patience': 40,
    'patience_limit': 50
})
```

### Multi-Asset Focus (emphasis on generalization)
```python
GrokkingTracker(
    main_task_weight=0.8,  # Higher main task weight
    vol_task_weight=0.2
)
```

## Integration with Existing Code

The grokking system is fully backward-compatible:

- **Original training**: `train.py` still works with grokking_mode=False
- **Model architecture**: No changes to BNN structure
- **Data pipeline**: Same multi-asset data processing
- **Checkpoints**: Enhanced checkpoints with grokking metadata

## Troubleshooting

### No Grokking Detected
- Increase training epochs (300-400)
- Reduce grok_threshold (0.005-0.01)
- Check plateau_threshold sensitivity
- Ensure sufficient training data

### Excessive Grokking Events
- Increase grok_threshold (0.02-0.03)  
- Increase plateau_threshold (0.005)
- Reduce window_size (8-10 epochs)

### Memory Issues with Extended Training
- Reduce batch_size (128 → 96)
- Enable gradient checkpointing
- Monitor GPU memory usage

This comprehensive grokking implementation provides your BNN cryptocurrency trading system with state-of-the-art capabilities for discovering delayed generalization improvements through extended training and intelligent plateau management.