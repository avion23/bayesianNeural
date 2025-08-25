# Multi-Task Bayesian Neural Network for Crypto Trading

A unified, production-ready BNN system for crypto price prediction with uncertainty estimation.

## 🚀 What This System Does

**Predicts crypto delayed rewards** using advanced multi-task Bayesian deep learning.

- **Main Task**: Long-horizon discounted reward prediction 
- **Auxiliary Task**: Realized volatility prediction for crisis detection  
- **Output**: Price predictions + volatility forecasts with uncertainty estimates
- **Performance**: 40-50% volatility correlation, cross-asset generalization

## 🎯 Key Features

### **Clean Architecture System**
- **CLI interface**: `cli.py` with clean command structure
- **Core training**: Pure functions in `src/training/core.py`
- **CMA-ES optimization**: `scripts/cma_optimize.py` for hyperparameter tuning
- **Organized data**: Structured `data/` directory with raw/processed separation


### **Clean Architecture**
- **Organized utilities**: `src/utils/` package with general modules
- **Backward compatibility**: Existing imports still work
- **Data-oriented**: Structured logging, minimal abstractions

## 📁 Project Structure

```
data/
├── raw/                   # Raw exchange data (reproducible sources)
│   ├── btc_minute_data/
│   ├── ethusdt_minute_data/
│   └── xmrusdt_minute_data/
├── processed/             # Clean training datasets
│   ├── btc_training.csv
│   ├── doge_training.csv
│   ├── ethusdt_training.csv
│   └── bnb_training.csv
└── samples/               # Small test files

src/
├── training/              # Clean architecture training system
│   ├── core.py           # Pure training functions
│   ├── config.py         # Configuration validation
│   └── results.py        # Result containers
├── utils/
│   └── general.py        # Math functions, schedules
├── models.py             # BNN with Student-t likelihood
├── trainer.py            # Batch training functions
├── datasets.py           # Multi-asset data loading
├── preprocessing.py      # Feature preprocessing
├── multitask_loss.py     # Multi-task loss wrapper
└── inference.py          # Production inference API

scripts/
└── cma_optimize.py       # CMA-ES hyperparameter optimization

cli.py                    # 🎯 Main CLI interface
results/                  # Training outputs and checkpoints
archive/                  # Archived datasets
```

## 🔧 Usage

### **1. Quick Start**
```bash
# CLI training with clean architecture
python cli.py train --assets data/processed/btc_training.csv --epochs 100

# Multi-asset training
python cli.py train --assets data/processed/btc_training.csv,data/processed/ethusdt_training.csv --epochs 50

# Training with multi-task BNN
python cli.py train --assets data/processed/btc_training.csv --epochs 100

# CMA-ES hyperparameter optimization
python scripts/cma_optimize.py --assets data/processed/btc_training.csv,data/processed/doge_training.csv --generations 50

```

### **2. Output Examples**

**Clean Console Output:**
```
[10:36:23] Training Mode: MULTI_TASK
[10:36:23] Assets: btc, eth, doge, bnb
[10:36:24] E1/250 (1.2s) | Fit=0.1234 | Main=0.1200 | Vol=0.0234 | Loss=0.4567 | Beta=0.0100 | Phase: main_focus
[10:36:25] E15/250 (1.1s) 🏔️ | Fit=0.1245 | Main=0.1210 | Vol=0.0235 | Loss=0.4456 | Beta=0.0120 | Phase: main_focus
[10:36:27] E50/250 (1.0s) | Fit=0.2567 | Main=0.2500 | Vol=0.0567 | Loss=0.3123 | Beta=0.0250 | Phase: vol_focus
```

**Structured Logs:**
- **Console**: Only epoch summaries (clean)
- **JSON**: `bnn_trader_batch_logs.jsonl` (detailed batch data)

### **3. Configuration Details**

| Mode | Epochs | Learning Rate | Hidden Size | Special Features |
|------|--------|---------------|-------------|------------------|
| **default** | 100 | 0.0008 | 349 | Deeper 3-layer BNN |
| **cma-es** | 75 | 0.00078 | 349 | CMA-optimized deeper network |

## 🧠 Multi-Task System

### **Task Coordination** 
Dynamic weighting system for multi-task optimization:
- **main_focus** (0.8, 0.2): Price prediction priority  
- **vol_focus** (0.4, 0.6): Volatility detection focus
- **balanced** (0.6, 0.4): Equal task importance

## 📊 Performance Results

### **Multi-Asset Training**
| Asset | Main Correlation | Vol Correlation | Combined Fitness |
|-------|------------------|-----------------|------------------|
| **BTC** | 25-35% | 40-50% | 0.30-0.40 |  
| **ETH** | 15-25% | 45-55% | 0.25-0.35 |
| **Combined** | 20-30% | 42-52% | 0.32-0.45 |

## ⚡ Performance Optimizations

### **Training Speed (M1 Max)**
- **Original**: 24.7s per epoch
- **Optimized**: 7.2s per epoch  
- **Speedup**: **71% faster (3.4x improvement)**

### **Key Optimizations Applied**
1. **Polars CSV Reading**: 5s saved - replaced pandas with Rust-based polars for 5x faster I/O
2. **Vectorized Preprocessing**: 10s saved - eliminated 894k numpy.std() calls with scipy filters  
3. **Tensor Pre-conversion**: 3s saved - convert datasets to PyTorch tensors upfront vs per-sample
4. **Eliminated GPU Sync**: 1s saved - removed .item() calls from training loops
5. **PyTorch Conv1D**: Minor gain - replaced scipy convolutions with device-native operations
6. **M1 MPS Optimizations**: Disabled GradScaler, optimized tensor layouts for Apple Silicon

### **Profiling Results**
```
Original Bottlenecks (24.7s):          Optimized (7.2s):
├─ Pandas CSV: 5.3s (21%)             ├─ Polars CSV: 0.2s (3%)  
├─ numpy.std(): 8.0s (32%)            ├─ Training: 4.1s (57%)
├─ tensor.item(): 1.2s (5%)           ├─ Forward pass: 2.0s (28%)
├─ Tensor conversion: 3.0s (12%)      ├─ Backward pass: 0.9s (12%)
└─ Training: 7.2s (30%)               └─ Remaining optimized
```


## 🏗️ Architecture Design

### **Deeper Network Architecture (Current)**
**3-Layer BNN**: Optimized depth for better pattern learning
- **Main BNN**: 512 → 256 → 3 (mean, log_scale, log_df)
- **Vol BNN**: 256 → 128 → 1 (volatility prediction)
- **Performance**: 0.2711 fitness (+26% vs shallow 2-layer)
- **Parameters**: CMA-ES optimized (lr=0.0008, hidden=349, vol_weight=0.29)

### **Multi-Task Architecture**
**Shared Feature Learning**: Both tasks benefit from common representation
- **Feature layers**: Deterministic MLP (shared between tasks)
- **Prediction heads**: Separate Bayesian branches for main + volatility
- **Multi-task learning**: Volatility acts as auxiliary supervision
- **Advantage**: Improved feature quality through dual objectives

## 🔍 Advanced Features

### **Inference with Uncertainty**
```python
from src.inference import BNNInference

# Load trained model
bnn = BNNInference.from_checkpoint("results/checkpoints/best_model.pth")

# Multi-sample prediction with uncertainty
result = bnn.predict_with_uncertainty(price_data, volume_data, n_samples=20)

print(f"Prediction: {result['mean_prediction']:.4f}")
print(f"95% CI: [{result['confidence_intervals']['95%']['lower']:.4f}, {result['confidence_intervals']['95%']['upper']:.4f}]")
print(f"Volatility: {result['volatility_prediction']:.4f}")
```

### **Custom Training Modes**
```python
from train import get_config, run_training_session

# Custom configuration
config = get_config('default')
config['epochs'] = 500
config['hidden_size'] = 512

# Run training
model, wrapper, history, config = run_training_session(config, 'custom', ['btc', 'eth'])
```

### **Logging Analysis**
```python
import json

# Load training analysis
with open('results/training_metrics.json', 'r') as f:
    data = json.load(f)

analysis = data['analysis']
print(f"Final fitness: {analysis['final_fitness']}")
print(f"Phase transitions: {analysis['phase_transitions_count']}")
print(f"Final fitness: {analysis['final_fitness']:.4f}")
```

## 🛠 Installation

```bash
# Install dependencies  
pip install torch>=2.0.0 pandas>=2.0.0 polars>=1.32.0 numpy>=1.24.0 scipy>=1.9.0 matplotlib>=3.7.0

# Test installation
python test_structure.py
```

## 🐛 Troubleshooting

### **Training Issues**
- **Import errors**: Run `python test_structure.py` to verify structure
- **CUDA/MPS**: System automatically selects available device
- **Memory**: ~2GB during training, reduce batch_size if needed

### **Poor Performance**
- **Increase epochs**: Better convergence with more training
- **Adjust learning rate**: Try different schedules
- **Check data**: Ensure sufficient training complexity

### **Logging Problems**
- **Missing logs**: Check write permissions in working directory
- **Console spam**: Structured logs go to `.jsonl`, console stays clean
- **JSON parsing**: Use `json.loads()` for each line in `.jsonl`

## 📈 Research Context

This implementation is based on recent research in:
- **Multi-task learning**: Joint optimization with dynamic task weighting
- **Bayesian deep learning**: Uncertainty quantification in financial markets
- **Student-t likelihood**: Heavy-tailed modeling for crypto returns

## 🔬 Development Status

**✅ Completed:**
- Unified training system with 3 modes
- Streamlined logging (console + JSON)  
- Utils package reorganization
- Backward compatibility maintained
- Structure testing framework

**🔄 Active Research:**
- Cross-asset generalization patterns
- Optimal plateau patience tuning
- Advanced uncertainty calibration

## 📄 License

Research and educational purposes. Cryptocurrency trading involves substantial risk.