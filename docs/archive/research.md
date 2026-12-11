> [!NOTE]
> Historical pre-v5.2 pure-NPN record. Superseded by the Stein–Weierstrass PFP, 11-node Gauss–Hermite variance head, and `summary_skip` design in [README.md](../../README.md) and [mathematics.md](../mathematics.md).

# Research position

This project implements the historical delayed-reward objective with a
sampling-free diagonal Gaussian Bayesian neural network.  It is deliberately
smaller than the former temporal/filtering pipeline.

The useful modeling distinction is straightforward:

- factorized Gaussian weights provide per-parameter posterior means and
  scales;
- analytical linear and NPN moment propagation gives a single predictive
  mean and variance;
- diagonal assumed-density filtering is an approximation because hidden
  covariance and higher-order dependence are discarded;
- Gaussian NLL and CRPS remain honest scores for the declared predictive
  contract.

The target is not a source reward column.  `target_mode` selects between the
discounted sum of future close log returns (defaults `gamma=0.9998`,
`horizon=549`, input window 61) and the log mean squared future close return
over the same horizon.  Feature normalization is train-only and target
intervals are purged and non-overlapping.

The experimental record — including the negative results that bound
what this repo can claim — is in [research_log.md](research_log.md).  In short: the
delayed-return target is a martingale null at the canonical horizon (a matched
ridge control gets test correlation -0.008 with a bootstrap CI spanning
zero), and the current evidence base is the `log_realized_volatility` target,
where the HAR-residual BNN recipe matches or narrowly beats a HAR-RV OLS
baseline on BTC and closes the gap on three further assets without
replicating the BTC-sized win.

Current points and uncertainty incumbents, with their caveats, are tracked in [leaderboard.md](leaderboard.md); the HAR comparison above is historical context.

Results should be compared prospectively across untouched chronological
periods and markets.  Report Gaussian NLL, Gaussian CRPS, interval coverage,
PIT calibration, correlation, direction, uncertainty decomposition, and
fee/turnover diagnostics.  Trading outcomes are downstream diagnostics, not
training or checkpoint-selection objectives.
