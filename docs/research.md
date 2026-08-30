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

The target is not a source reward column.  It is the discounted sum of future
close log returns with defaults `gamma=0.9998`, `horizon=549`, and input window
61.  Feature normalization is train-only and target intervals are purged and
non-overlapping.

Results should be compared prospectively across untouched chronological
periods and markets.  Report Gaussian NLL, Gaussian CRPS, interval coverage,
PIT calibration, correlation, direction, uncertainty decomposition, and
fee/turnover diagnostics.  Trading outcomes are downstream diagnostics, not
training or checkpoint-selection objectives.
