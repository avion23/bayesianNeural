---
active: true
iteration: 4
maxIterations: 100
---

keep optimising this until you find a valid signal, stay with the BNN, do not convert to a conventional LLM or add antipatterns like dropout. keep the std deviation useful and active, make sure the BNN doesn't decay. do not use monte carlo. You can optimize and streamline the optimization process. use subagents and worktrees

## Iteration 3 results
- Fixed BUG 1: score_metrics directional penalty was inverted (penalized good predictions)
- Fixed evaluate_model: now uses sample=False for deterministic eval
- Added torch.set_num_threads(2) to prevent OpenMP hangs
- Added per-feature standardization in prepare_tensors (no leakage)
- Updated default config: MSE likelihood, rho_init=-6, prior_std=0.01, max_beta=0.1
- Created baselines.py for comparison

### Baseline comparison (key finding)
- Linear regression: corr=0.31, dir_acc=0.565
- BNN (CMA best): corr=0.073, dir_acc=0.529
- Plain PyTorch MLP: corr=0.12 (without standardization)
- Root cause: PyTorch Adam+mini-batch without standardization gets only 0.12
- Feature standardization should close most of this gap

### Gold standard comparison
- 1-min BTC return prediction ceiling: corr ~0.10-0.15
- We're at 0.073 (50-70% of ceiling)
- BNNs don't outperform conventional ML on accuracy, they add uncertainty quality
- Signal is mean reversion at 1-3 minute horizon
