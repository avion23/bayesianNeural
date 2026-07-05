# Cryptocurrency Delayed Rewards Prediction System

BNN-based cryptocurrency prediction system targeting delayed rewards over extended horizons. Research-focused architecture with OHLCV feature engineering and uncertainty quantification.

## Current Status

**Results (100-epoch training on BTC data):**
- Correlation: ~0.04 (reward prediction at 1967-timestep horizon has very low SNR)
- Directional accuracy: ~51% (near chance)
- Calibration: KS stat 0.040, 90% coverage 90.1% (well-calibrated after epistemic variance fix)
- Cold posterior (beta<1) hurts here — KL weight must stay tiny because KL magnitude (~74K) overwhelms data likelihood (~1.7)

**Key finding:** Predictive distributions were miscalibrated because epistemic variance was detached from the NLL loss. Fix: include epistemic variance in total_var. Results: 50% coverage 69.6%→54.8%, KS stat 0.102→0.040.

## Technical Architecture

**Model:** Bayesian Neural Network (BNN) with variational inference
- 5D OHLCV input features → log returns → normalized features  
- Delayed rewards target: gamma-weighted cumulative future returns
- Gaussian likelihood with mean/variance prediction
- Epistemic + aleatoric uncertainty via PFP (Probabilistic Forward Pass)

**Data Processing:**
- Polars-based CSV loading (6M+ rows of BTC 1m data)
- 80/20 train/val split with gap buffer
- Feature normalization via IQR robust scaling
- Preprocessing cache with MD5 hashing

**Optimization:** CMA-ES hyperparameter search across 6 dimensions
- Learning rate, gamma, horizon, hidden size, prior std, window size
- Cached datasets/models for evaluation speedup

## 🔧 Quick Start: How to Use

The system is controlled via a clean and powerful Command Line Interface (`cli.py`).

### 1. Train a Model

Train a model on one or more assets using pre-processed data files.

```bash
# Train on a single asset (Bitcoin)
python cli.py train --assets data/processed/btc_training.csv --epochs 100 --name "BTC_Run_1"

# Train on multiple assets for better generalization
python cli.py train --assets data/processed/btc_training.csv,data/processed/eth_training.csv --epochs 50 --name "Multi_Asset_Run"
```
The console provides clean, epoch-by-epoch summaries, while detailed logs are saved to structured JSON files.

```
[10:36:23] Training on assets: ['data/processed/btc_training.csv', 'data/processed/eth_training.csv']
[10:36:23] Output directory: results/Multi_Asset_Run_20231027_103623
[10:36:24] E 1/50 (1.2s) | Train Loss=0.4567 | Val Corr=0.1234 | Best=0.1234 🏔️
[10:36:25] E 2/50 (1.1s) | Train Loss=0.4456 | Val Corr=0.1245 | Best=0.1245 🏔️
...
[10:37:15] TRAINING COMPLETE
[10:37:15]   Final Correlation: 0.1582
[10:37:15]   Best Fitness:      0.1662
```

### 2. Find Optimal Hyperparameters

Use the Covariance Matrix Adaptation Evolution Strategy (CMA-ES) script to automatically find the best hyperparameters for your dataset.

```bash
# Run CMA-ES optimization for 50 generations
python scripts/cma_optimize.py \
  --assets data/processed/btc_training.csv,data/processed/doge_training.csv \
  --generations 50 \
  --population 20
```
This script leverages aggressive caching to run incredibly fast, making sophisticated hyperparameter tuning feasible.

### 3. Make Predictions with Uncertainty

Use the inference API to load a trained model and generate predictions with confidence intervals.

```python
from src.inference import BNNInference

# Load the best model from a training run
bnn = BNNInference.from_checkpoint("results/checkpoints/best_model.pth")

# Get a prediction with uncertainty from 20 model samples
result = bnn.predict_with_uncertainty(price_data, n_samples=20)

print(f"Prediction: {result['mean']:.4f}")
print(f"95% CI: [{result['pred_interval_95']['lower']:.4f}, {result['pred_interval_95']['upper']:.4f}]")
print(f"Total std: {result['std']:.4f}")
print(f"Epistemic std: {result['epistemic_std']:.4f}")
print(f"Aleatoric std: {result['aleatoric_std']:.4f}")
```

`BNNInference.from_checkpoint(path, device="cpu")` loads a saved checkpoint (expects keys: `config`, `asset_stats`, `model_state_dict`) and reconstructs the BNN model and preprocessor.

## Critical Issues Identified

**Architecture Problems:**
- BNN computational overhead with no performance benefit over deterministic ensembles
- Prediction horizon (1.4 days) exceeds signal decay window (30-120 minutes)
- Raw OHLCV→log returns lacks sophisticated feature engineering

**Methodology Failures:**  
- Single temporal split fails to validate across market regimes
- Missing volatility clustering, cross-asset correlations, order book features
- No directional accuracy or PnL simulation under realistic trading constraints

**Performance Ceiling:**
- 0.28 correlation insufficient for profitable trading with slippage/fees
- Signal-to-noise ratio inadequate at current prediction horizon
- Fair comparison proves OHLCV features add no predictive value

## Performance Optimizations Achieved

**Training Pipeline Speedups:**
- Polars (Rust-based) CSV loading replacing pandas
- Vectorized preprocessing with efficient tensor operations
- Aggressive caching for datasets, models, and DataLoaders
- MPS backend optimization for Apple Silicon

**CMA-ES Hyperparameter Optimization:**
- Pre-loaded data to eliminate repeated I/O
- Cached preprocessed datasets by configuration hash
- Model object reuse across evaluations
- Reduced per-evaluation overhead from object creation

## Critical Limitations & Recommendations

**Architecture Issues:**
- BNN computational overhead without proven benefit over ensembles
- 1967-timestep horizon likely exceeds practical signal decay
- Raw OHLCV features lack sophisticated engineering

**Methodology Improvements Needed:**
- Walk-forward validation across market regimes
- Advanced features: volatility clustering, cross-correlations, order flow
- Directional accuracy and realistic PnL simulation
- Shorter prediction horizons (30-120 minutes) where signal exists

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/your-repo.git
    cd your-repo
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    # Or manually:
    pip install torch polars numpy scipy cma
    ```

## 🐛 Troubleshooting

*   **Import Errors**: Ensure you are running commands from the root directory of the project.
*   **Slow Performance**: The system auto-detects `cuda` (NVIDIA) or `mps` (Apple Silicon). If you have a compatible GPU and performance is poor, check that your PyTorch installation correctly supports it.
*   **Memory Issues**: For very large datasets, you can reduce the `batch_size` via the CLI (`--batch-size 32`) to lower VRAM/RAM usage.

## 📄 License

Research and educational purposes. Cryptocurrency trading involves substantial risk.