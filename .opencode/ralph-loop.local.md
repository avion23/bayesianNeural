---
active: true
iteration: 5
maxIterations: 100
---

keep optimising this until you find a valid signal, stay with the BNN, do not convert to a conventional LLM or add antipatterns like dropout. keep the std deviation useful and active, make sure the BNN doesn't decay. do not use monte carlo. You can optimize and streamline the optimization process. use subagents and worktrees

## Iteration 4 results
- Ported sister repo improvements: zero-copy TensorBatchLoader, OMP fix, ECE,
  gradient clipping for rho, noise prefill, weight decay separation, best-state
  restore, eval_interval, two-parameter PFP calibration
- CMA ran 361 evals (9 generations, early stopping)
- **Best fitness: 0.303** (4x improvement over iter 3's 0.073)
- Best correlation: 0.305, dir_acc: 0.570, active_dir_acc: 0.584
- Best config: window=20, hidden=176, gamma=0.548, horizon=73, 8 epochs
- Threshold analysis: at 0.00036 threshold, dir_acc=0.731 (3.6% coverage)
- Fold std: 0.038 (consistent across folds)

### Key improvements that drove the 4x gain
1. BUG 1 fix (inverted directional penalty) — stopped CMA from avoiding good models
2. Feature standardization — closed gap between sklearn (0.31) and PyTorch (0.12)
3. Deterministic eval (sample=False) — cleaner signal for correlation
4. MSE likelihood — prevents log_var escape hatch
5. Noise prefill + zero-copy loader — faster training, more evals per minute
6. Gradient clipping for rho — stabilizes posterior width learning
7. Best-state restore — peak-fitness weights survive overfitting

### What's still unknown
- Held-out test performance (CMA used 3-fold CV, no held-out split yet)
- Whether corr=0.305 survives realistic fees (was 0.17 before, now 4x higher)
- Whether the signal is mean-reversion or something else at this config
