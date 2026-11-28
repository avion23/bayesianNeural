# Architecture

```text
Parquet / CSV / Irregular Tick Stream
  -> Causal validation & timestamp-gap mask
  -> Base return features + optional causal RV / Garman-Klass / downside semivariance
  -> Purged chronological train / validation / test splits
  -> Train-only robust scaling + target centering + ZCA summary whitening
  -> Precomputed static window transforms (10 * tanh(x / 10), summary_raw, vov_x)
  -> BayesianLinear(64) -> NPN -> BayesianLinear(32) -> Exact 32x32 Weierstrass NPN -> BayesianLinear(2)
     + Bayesian summary_skip + heteroskedastic vov_head
  -> Closed-form log-normal Spiegelhalter-Lauritzen variance head
  -> Predictive moments (mean, aleatoric_variance, epistemic_variance, total_variance)
```

## Design Principles

1. **Zero Monte Carlo & Zero Dropout**: Both training (`elbo_gaussian_nll`) and
   inference (`predict`) propagate analytical Gaussian moments in a single pass.
2. **Data-Oriented Hot Path**:
   - `O(N)` prefix-sum volatility targets and `O(|A| * H)` anchor-only discounted returns.
   - Static input transforms (`tanh` soft-clip, window summary, vol-of-vol features)
     are precomputed once into contiguous `PrecomputedInputs` buffers before the
     epoch loop (`training.py`), avoiding per-epoch recomputation.
   - Eval-mode weight second moments cache automatically on parameter `_version`.
   - `predict_split` writes directly into pre-allocated Structure-of-Arrays buffers.
3. **Causality & Split Discipline**:
   - At anchor $t$, features end at transition $t-1 \to t$; targets begin at $t \to t+1$.
   - Windows crossing timestamp gaps are dropped.
   - `Normalizer`, `summary_whiten`, and calibration constants fit strictly on training
     or validation splits — test is evaluated once on the frozen checkpoint.
