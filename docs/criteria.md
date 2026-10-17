# Supported-system criteria

The implementation is intentionally one small, auditable path rather than a
collection of interchangeable architectures.

## Required behavior

1. Derive the configured target — the discounted future-close sum or the log
   realized variance — from raw unclipped prices.
2. Use only causal OHLCV-return features and a lag-1 close return.
3. Reject invalid market streams and gap-crossing examples.
4. Keep chronological, purged, non-overlapping train/validation/test splits.
5. Fit normalization on training data only.
6. Use the `flatten -> 128 -> NPN -> 64 -> NPN -> 2` network (default widths;
   configurable through `hidden_sizes`, default `(128, 64)`).
7. Propagate factorized Gaussian moments without sampling.
8. Report aleatoric, epistemic, and additive total variance.
9. Train with Gaussian NLL plus scheduled analytical KL using AdamW.
10. Select epochs only by validation predictive NLL and test once afterward.
11. Preserve useful atomic epoch progress and strict incompatible checkpoints.
12. Report proper scores, calibration, direction (null with a note when the
    split target has a single sign), and fee/turnover diagnostics.

## Approximation boundary

The factorized posterior and diagonal assumed-density moment propagation are
approximations.  They do not represent a full joint posterior over all
nonlinear network weights.  The source and documentation use that language
explicitly; no exact-integral claim is made for the network.

## Verification scope

Focused tests cover the target formula and causality, gap rejection and split
purging, train-only scaling, analytical moments and variance decomposition,
KL gradients, CPU training/checkpoint smoke behavior, schema rejection, and
normal progress events, including bitwise phase-8 replica state equivalence; separate certificate scripts verify published references.
