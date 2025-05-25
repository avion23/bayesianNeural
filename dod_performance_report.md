# Bug Fixes Applied

## Critical Target Alignment Fix
- **Issue**: Model predicted rewards at end of input window (past/present) instead of after window (future)
- **Fix**: Changed `target_indices = i * stride + window - 1` to `target_indices = i * stride + window`
- **Impact**: Model now learns to predict future rewards correctly

## DataManager Implementation  
- Centralized data loading and sequence caching
- Cache key includes both window_size and stride
- Proper bounds checking with valid_mask filtering

## Validation Fixes
- Chronological train/validation split (no random sampling)
- MSE calculated only on validation set (prevents data leakage)
- Removed plotting during fitness evaluation

## Status
Core bugs fixed. Run benchmarks for actual performance data.
