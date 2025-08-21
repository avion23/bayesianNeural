# Bayesian Neural Network for Bitcoin Price Prediction

A unified Student-t Bayesian Neural Network framework with CMA-ES optimization and uncertainty quantification.

## Overview
Refactored BNN system for cryptocurrency prediction with:
- **Unified interfaces** - Models return dicts, not complex tuples  
- **Consolidated losses** - Gaussian, Student-t, MSE unified into one interface
- **Multi-task learning** - Price prediction + volatility prediction
- **CMA-ES optimization** - Robust hyperparameter tuning across crypto assets
- **Production ready** - ~500 LoC vs 1700+ original, clean APIs

## Architecture

```
src/
├── models.py          # BNN with dict outputs, unified likelihood  
├── trainer.py         # Training loop with streamlined API
├── utils.py           # Losses, schedulers, sampling, beta annealing
├── datasets.py        # Sliding-window dataset pipeline
├── preprocessing.py   # Feature preprocessing & normalization
└── inference.py       # Inference with uncertainty
train.py               # Standard training entrypoint
cma_optimize.py        # CMA-ES hyperparameter optimization
```

**Key Improvements**
- Dict-based outputs eliminate tuple unpacking complexity
- Single likelihood parameter replaces multiple boolean flags
- Consolidated beta scheduling (3 functions → 1)
- Unified prediction sampling eliminates code duplication

## Training Modes

### 1. Normal Training
```bash
python3.11 train.py
```

Runs standard BNN training with CMA-ES optimized parameters:
- Window size: 1952
- Hidden size: 344  
- Student-t likelihood with volatility prediction
- Multi-task loss weighting
- Early stopping with correlation monitoring

### 2. CMA-ES Optimization
```bash
python3.11 cma_optimize.py combined 2000 btc,eth
```

Optimizes hyperparameters across BTC + ETH:
- `gamma` (discount factor): (0.994, 0.999)
- `horizon` (prediction window): (800, 2500)  
- `learning_rate`: (0.0003, 0.005)
- `hidden_size`: (128, 512)
- `batch_size`: (32, 512)
- `vol_weight`: (0.05, 0.8)
- `beta_schedule`: linear/cosine/exponential

Outputs results to `results/evaluations/cma_multi_asset_results/`

### 3. Inference
```python
from src import BNNInference

bnn = BNNInference.from_checkpoint("model.pth")
result = bnn.predict_with_uncertainty(price_data, volume_data)

print(f"Mean: {result['mean_prediction']:.4f}")
print(f"95% CI: {result['confidence_interval']}")
```

## Core Components

### BNN Model
```python
from src import BNN

model = BNN(
    window_size=512,
    likelihood="student-t",
    predict_volatility=True
)

outputs = model(x_price, x_volume)
# Returns: {"mean": ..., "log_scale": ..., "log_df": ..., "volatility": ..., "kl": ...}
```

### Training
```python
from src import BNNTrainer

trainer = BNNTrainer(
    model=model,
    optimizer=optimizer,
    schedule_type="cosine",
    validation_samples=10
)

trained_model = trainer.train(train_loader, val_loader, epochs=50)
```

### Uncertainty Sampling
```python
from src.utils import sample_predictions

predictions = sample_predictions(model, x_price, x_volume, n_samples=20)
# Returns: mean, epistemic_var, aleatoric_var, total_var, pred_interval_95, pred_interval_80
```

## Performance

**Current Results**
- Best correlation: 34.51% on BTC test data
- Architecture: Student-t likelihood with heavy-tail modeling
- Uncertainty: Full epistemic + aleatoric decomposition
- Training: ~30 epochs with early stopping
- Multi-task: Price prediction + volatility correlation

**CMA-ES Optimization**
- Expected fitness: 34.55% (18.8% main + 52.5% vol)
- Cross-asset generalization tested on BTC → ETH
- Robust parameter bounds prevent convergence issues

## Troubleshooting

### CMA-ES Convergence Issues
1. **Check data files exist**: `btc_training_fixed.csv`, `ethusdt_training_data_full.csv`
2. **Verify parameter bounds**: Not too restrictive
3. **Debug fitness function**: Ensure not returning -inf for all evaluations

### Training Crashes
1. **Dataset size**: Ensure length > training split + gap
2. **Memory**: ~2GB during training, <1GB inference
3. **Volatility loss**: Tune `vol_weight` (0.2-0.4 range)

### Import Errors (Fixed)
- ✅ `smooth_kl_annealing` → `beta_schedule`  
- ✅ `use_student_t=True` → `likelihood="student-t"`
- ✅ Tuple unpacking → dict access
- ✅ Parameter signature mismatches

## Architecture Details

### Student-t Likelihood
```python
# Heavy-tailed modeling for crypto returns
outputs = model(x_price, x_volume)
mean = outputs["mean"]
log_scale = outputs["log_scale"] 
log_df = outputs["log_df"]

# Automatic parameter constraints in compute_loss()
pred_scale = torch.clamp(torch.nn.functional.softplus(log_scale) + 1e-4, min=1e-4, max=100.0)
pred_df = torch.clamp(torch.nn.functional.softplus(log_df) + 2.1, min=2.1, max=100.0)
```

### Multi-task Loss
```python
# Unified loss computation
total_loss, vol_loss = compute_loss(
    outputs, target, vol_target, 
    likelihood="student-t", 
    dataset_size=len(dataset), 
    beta=0.1, 
    vol_weight=0.2
)
```

### Beta Scheduling
```python
# Unified scheduler for KL annealing
beta = beta_schedule(
    epoch, total_epochs, dataset_size,
    by="epoch", 
    schedule_type="cosine",
    max_beta=0.1
)
```

## Recent Fixes

**Critical bugs resolved:**
1. `NameError: vol_pred not defined` in validation loop
2. CMA-ES double-indexing causing TypeError  
3. Multitask loss weighting inconsistency
4. Import errors from refactoring

**Status**: ✅ All syntax validated, imports fixed, ready for execution

## Data Requirements

- `btc_training_fixed.csv` - Bitcoin training data
- `ethusdt_training_data_full.csv` - Ethereum data for cross-asset testing
- Format: OHLCV with timestamp, requires preprocessing pipeline

## License

Research and educational purposes. Cryptocurrency trading involves substantial risk.