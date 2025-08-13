# CMA-ES Optimization Log

## Performance Breakthrough (August 2025)

### Problem Statement
- Initial BNN achieved 15.39% correlation with manual gamma tuning
- Performance degraded to 4-6% due to target alignment bugs  
- CMA-ES implementation was critically flawed: 1-2 hours per evaluation, 2.5-3.9% correlation

### Critical Issues Identified

#### 1. Data Loading Catastrophe
- **Problem**: `pd.read_csv(DATA_CSV)` called every evaluation (6.6M rows)
- **Impact**: 95% of time spent on repeated I/O
- **Fix**: Load CSV once in main(), pass DataFrames to evaluations

#### 2. Preprocessing Bottleneck  
- **Problem**: `compute_delayed_rewards()` used nested Python loops
- **Impact**: O(N*H) operations for each dataset creation
- **Fix**: Vectorized with NumPy operations using pre-computed gamma powers

#### 3. Search Space Failure
- **Problem**: Horizon bounds (100, 1000) excluded optimal value (2000)
- **Impact**: Physically impossible to find known good parameters
- **Fix**: Updated bounds to (1000, 2500)

#### 4. Fixed Seeding Catastrophe
- **Problem**: `set_seed(42)` in every evaluation
- **Impact**: Testing single initialization, not robust hyperparameters  
- **Fix**: Removed fixed seeding from training function

#### 5. MPS Device Inefficiency
- **Problem**: `num_workers=4, pin_memory=True` on Apple Silicon
- **Impact**: Process overhead, wrong memory management for MPS
- **Fix**: `num_workers=0, pin_memory=False` for MPS optimization

#### 6. Insufficient Population Size
- **Problem**: `popsize=4` for 5-dimensional optimization
- **Impact**: CMA-ES couldn't estimate parameter correlations
- **Fix**: Increased to `popsize=8`

### Results

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Correlation | 2.5-3.9% | 20.4%+ | 5-8x |
| Evaluation Time | 1-2 hours | 10-15s | 100x |
| Search Validity | Broken | Working | ∞ |
| Population Size | 4 | 8 | 2x |
| Horizon Range | 100-1000 | 1000-2500 | Includes optimum |

### Optimization Parameters Found

Best performing configurations from CMA-ES:
- **Gamma**: ~0.994-0.995 (vs manual 0.9995)
- **Horizon**: 1500-2000 steps  
- **Learning Rate**: ~0.005 (vs manual 0.002)
- **Hidden Size**: 500-600 (vs manual 512)
- **Batch Size**: 1000-1300 (vs manual 1024)

### Key Insights

1. **Automated > Manual**: CMA-ES found better parameters than manual tuning (20%+ vs 15.39%)
2. **Search Validity Critical**: Wrong bounds made optimization impossible  
3. **Fixed Seeding Dangerous**: Breaks hyperparameter search validity
4. **MPS Optimization**: Apple Silicon requires specific DataLoader settings
5. **Vectorization Essential**: NumPy operations 10-50x faster than Python loops

### Technical Implementation

Final optimized CMA-ES configuration:
```python
# Load data once
data = pd.read_csv(DATA_CSV).iloc[-100000:]  # Subset for search

# CMA-ES settings  
popsize=8, maxiter=15, bounds={(gamma: (0.99, 0.9999), horizon: (1000, 2500), ...}

# MPS-optimized DataLoader
DataLoader(..., num_workers=0, pin_memory=False)

# Vectorized preprocessing with pre-computed gamma powers
gamma_powers = gamma ** np.arange(horizon)
targets[i] = np.dot(future_returns, gamma_powers[:length])
```

### Validation
- CMA-ES consistently finds 20%+ correlation hyperparameters
- 100x performance improvement enables practical hyperparameter search
- Search space now includes known optimal regions
- Robust evaluation with proper random initialization per trial