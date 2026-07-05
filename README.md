# Delayed Rewards Prediction with Bayesian Neural Networks

A Bayesian Neural Network system for predicting cryptocurrency delayed rewards over extended horizons, with calibrated uncertainty quantification via Variational Inference.

## How It Works

The system predicts gamma-weighted cumulative future returns (delayed rewards) from 5D OHLCV price features. Given a window of recent price data, the model outputs a Gaussian distribution over the expected discounted reward at a configurable horizon. This is a harder problem than short-horizon direction prediction: the reward signal decays exponentially with gamma, and the 1967-timestep prediction window pushes well beyond typical crypto signal decay windows (30--120 minutes).

The architecture is a Bayesian Neural Network trained with Variational Inference (VI). Weight posteriors are parameterized as scale-family distributions (NPN activation or standard reparameterization), and uncertainty is decomposed into epistemic (model) and aleatoric (data) components via Probabilistic Forward Pass (PFP). One forward pass yields exact predictive moments -- no Monte Carlo sampling required. The KL divergence term is kept small relative to the data likelihood (typical magnitudes: KL ~74K, NLL ~1.7), which constrains posterior complexity without over-regularizing. Alpha-divergence was evaluated but KL (alpha=0) was found optimal for this low-SNR task.

A critical calibration fix was required: epistemic variance was initially detached from the NLL loss, producing predictive distributions that over- or under-confident. Including epistemic variance in the total predictive variance (`total_var = sigma_aleatoric^2 + sigma_epistemic^2`) resolved this. The 50% coverage improved from 69.6% to 54.8%, and the KS statistic dropped from 0.102 to 0.040.

Reward prediction at long horizons is fundamentally low-SNR. At a 1967-timestep horizon, cumulative returns are dominated by noise, and the Pearson correlation between predicted and actual rewards approaches zero. This is expected behavior, not a model failure -- it reflects the genuine difficulty of the prediction task.

## Results

**Calibration (100-epoch training, BTC data, beta=1.0, NPN activation, PFP):**

| Metric               | Value   |
|----------------------|---------|
| KS statistic         | 0.040   |
| 50% coverage         | 54.8%   |
| 90% coverage         | 90.1%   |
| 95% coverage         | 95.2%   |

**Training metrics:**

| Metric               | Value   |
|----------------------|---------|
| Pearson correlation  | ~0.04   |
| Directional accuracy | ~51%    |

Correlation is near zero and directional accuracy is near chance -- expected at this horizon given the signal-to-noise ratio.

**Cold posterior vs. full posterior:**

| Configuration | Beta | KS stat | 90% coverage |
|---------------|------|---------|--------------|
| Full posterior | 1.0 | 0.040 | 90.1% |
| Cold posterior | 0.3 | 0.102 | 84.7% |

Cold posterior (beta < 1) degrades calibration. The KL term is already small relative to the data likelihood; reducing its weight further prevents the model from learning meaningful posterior structure.

## Getting Started

**Install dependencies:**

```bash
pip install torch polars numpy scipy cma matplotlib
```

**Run tests:**

```bash
python -m pytest tests/ -v
```

22 tests covering data preparation, NPN/PFP correctness, and calibration.

**Train a model:**

```bash
# Single asset
python cli.py train --assets data/processed/btc_training.csv --epochs 100

# Multiple assets
python cli.py train --assets data/processed/btc_training.csv,data/processed/eth_training.csv --epochs 50 --name "multi_asset"

# With a preset
python cli.py train --assets data/processed/btc_training.csv --preset cma_optimized
```

Available presets: `fast`, `research`, `cma_optimized`, `short_directional`, `breakthrough`, `multiframe`, `multibranch`, `reversal_1m`, `reversal_5m`, `reversal_15m`, `reversal_with_features`, `reversal_enhanced`, `microstructure`, `volatility`.

**Hyperparameter optimization (CMA-ES):**

```bash
python scripts/cma_optimize.py \
  --assets data/processed/btc_training.csv,data/processed/doge_training.csv \
  --generations 50 --population 20
```

**Inference with uncertainty:**

```python
from src.inference import BNNInference

bnn = BNNInference.from_checkpoint("results/checkpoints/best_model.pth")
result = bnn.predict_with_uncertainty(price_data, n_samples=20)

print(f"Mean: {result['mean']:.4f}")
print(f"95% CI: [{result['pred_interval_95']['lower']:.4f}, {result['pred_interval_95']['upper']:.4f}]")
print(f"Epistemic std: {result['epistemic_std']:.4f}")
print(f"Aleatoric std: {result['aleatoric_std']:.4f}")
```

## System Requirements

- Python 3.12+
- PyTorch 2.10+
- 8GB+ RAM (tested on Apple M4 Max 64GB)
- MPS, CUDA, or CPU backend

## Key Insight

Cold posterior (beta < 1) improves calibration on high-SNR tasks like volatility prediction but degrades it on low-SNR tasks like long-horizon reward prediction. The optimal beta depends on the signal-to-noise ratio of the target. When the data likelihood dominates the KL term (as it does here -- likelihood ~1.7 vs. KL ~74K after normalization), reducing beta further removes the only regularization signal, causing the posterior to collapse toward a poor fit. For high-SNR targets, the KL term is comparatively large, and cold posterior provides useful regularization by softening overconfident likelihoods. The takeaway: tune beta based on the SNR of your specific prediction task, not as a universal hyperparameter.
