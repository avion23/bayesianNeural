#!/usr/bin/env python3.13
"""Phase 23 PRE-REGISTRATION: volatility-only fair probabilities, no tuning.

A: Use phase-22 RunConfig/data conventions (BTC 1m, chronological purged
70/15/15 split, window=61, horizon=stride=15, train-only normalization).
On non-overlapping TEST windows, strike=close[t0], y=1[close[t0+15]>strike].
At tau=(15,10,5,2,1), known x=log(close[t0+15-tau]/strike), use
Phi(x/(sigma15*sqrt(tau/15))). Fit phase-22 HAR-(15,75,330) OLS on TRAIN,
evaluate once at t0, and hold that volatility fixed throughout each window.
Target is log(MEAN minute squared returns), normalized by division only:
sigma15 = sqrt(15 * exp(mu_normalized * target_scale)). No lognormal
residual-variance correction: this is a plug-in log-RV point forecast.
Report Brier per tau and pooled for calculator, always-0.5, hard-sign
(1 if x>0, 0 if x<0, .5 if x==0). The tau=15 row is trivially .25.
Rule A: calculator beats hard-sign iff pooled Brier(calculator) < pooled
Brier(hard-sign), and beats always-0.5 iff pooled Brier < .25.

B: Same calculator with constant sigma15=TRAIN std of raw 15m log returns
(ddof=0). Delta Brier=model minus constant, paired per window (average
across all five checkpoints before bootstrap). Phase-15 nonoverlapping-block
kernel, B=2000, blocks=100 consecutive windows, fixed seed=232026, 95%
percentile CI; discard incomplete final block in resampling only, not points.
Rule B: volatility forecast improves probabilities iff delta-Brier CI
excludes zero in the negative direction. Also report per-tau paired CIs.
All checkpoints of each window stay together. No test-tuned calibration,
direction forecast, model selection, leaderboard change or profitability claim.
Expected sanity pattern: mid-window gains over hard-sign, trivial at tau=15.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase23_fairvalue_validation.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bayesian_neural.baseline import fit_rv_ols  # noqa: E402
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import prepare_data, read_parquet  # noqa: E402
from bayesian_neural.fair_value import sigma_remaining  # noqa: E402
from scripts.phase15_decision_rule import draw_indices  # noqa: E402

OUT = ROOT / "results" / "phase23"
TAUS = (15, 10, 5, 2, 1)
BLOCK, DRAWS, SEED = 100, 2000, 232026


def main():
    started = time.perf_counter()
    config = RunConfig.from_dict(json.loads((ROOT / "config.canonical_vol_15m.json").read_text()))
    market = read_parquet(ROOT / "data/processed/btc_training.parquet",
                          exchange="binance", symbol="BTC_USDT")
    data = prepare_data(market, config)
    if data.expected_interval_ns != 60_000_000_000 or config.horizon != 15:
        raise ValueError("Requires 15-minute targets on one-minute bars")
    close = market.close
    anchors = data.test.end_bar
    if np.any(np.diff(anchors) < 15):
        raise ValueError("Test windows must not overlap")
    y_train = data.normalizer.normalize_targets(data.train.targets).astype(float)
    model = fit_rv_ols(close, horizons_bars=(15, 75, 330),
                       anchors=data.train.end_bar, targets=y_train)
    mu = model.predict(close, anchors)
    # Target=log(mean(r_minute**2)); undo scale only, then sum 15 minute variances.
    sigma15 = np.sqrt(15 * np.exp(data.normalizer.denormalize_targets(mu)))
    constant = float(np.std(np.log(close[data.train.target_end_bar] / close[data.train.end_bar])))
    y = (close[data.test.target_end_bar] > close[anchors]).astype(float)
    losses = {name: [] for name in ("calculator", "always_half", "hard_sign", "constant_sigma")}
    for tau in TAUS:
        x = np.log(close[anchors + 15 - tau] / close[anchors])
        p = norm.cdf(x / (sigma15 * sigma_remaining(1.0, tau)))
        p_constant = norm.cdf(x / sigma_remaining(constant, tau))
        hard = np.where(x > 0, 1., np.where(x < 0, 0., .5))
        for name, prediction in (("calculator", p), ("always_half", .5),
                                 ("hard_sign", hard), ("constant_sigma", p_constant)):
            losses[name].append((prediction - y) ** 2)
    losses = {name: np.column_stack(v) for name, v in losses.items()}
    delta = losses["calculator"] - losses["constant_sigma"]
    usable = len(y) // BLOCK * BLOCK
    if usable < BLOCK:
        raise ValueError("Too few windows for registered bootstrap")
    rng = np.random.default_rng(SEED)
    samples = np.array([delta[draw_indices(usable, BLOCK, rng)].mean(axis=0)
                        for _ in range(DRAWS)])
    rows = {}
    for i, tau in enumerate(TAUS):
        rows[str(tau)] = {name: float(v[:, i].mean()) for name, v in losses.items()}
        rows[str(tau)].update(delta_brier=float(delta[:, i].mean()),
                             delta_brier_ci95=np.quantile(samples[:, i], [.025, .975]).tolist())
    pooled = {name: float(v.mean()) for name, v in losses.items()}
    pooled.update(delta_brier=float(delta.mean()),
                  delta_brier_ci95=np.quantile(samples.mean(axis=1), [.025, .975]).tolist())
    better_hard = pooled["calculator"] < pooled["hard_sign"]
    better_half = pooled["calculator"] < .25
    better_constant = pooled["delta_brier_ci95"][1] < 0
    a = (f"A: calculator pooled Brier {pooled['calculator']:.9f} "
         f"{'beats' if better_hard else 'does not beat'} hard-sign {pooled['hard_sign']:.9f} "
         f"and {'beats' if better_half else 'does not beat'} always-0.5 (0.250000000).")
    b = (f"B: volatility forecast {'improves' if better_constant else 'does not establish improvement in'} "
         f"probabilities versus constant sigma (Brier {pooled['constant_sigma']:.9f}), "
         f"delta {pooled['delta_brier']:+.9f}, 95% CI {pooled['delta_brier_ci95']}.")
    limitation = ("Idealized driftless Gaussian log returns and constant per-minute variance; "
                  "no fees/spreads or verified actual-market settlement rules, so this is not a profit claim.")
    result = {
        "config": config.to_dict(), "split_counts": {
            s: len(getattr(data, s)) for s in ("train", "validation", "test")},
        "gap_dropped_examples": dict(data.gap_dropped_examples),
        "test_anchor_first": int(anchors[0]), "test_anchor_last": int(anchors[-1]),
        "test_zero_return_windows": int(np.sum(close[data.test.target_end_bar] == close[anchors])),
        "target_conversion": "sigma15=sqrt(15*exp(mu_normalized*target_scale)); log mean squared minute returns",
        "target_scale": data.normalizer.target_scale, "har_fit": model.to_dict(),
        "constant_sigma15_train": constant,
        "model_sigma15_test_quantiles": np.quantile(sigma15, [0, .25, .5, .75, 1]).tolist(),
        "per_minutes_remaining": rows, "pooled": pooled,
        "pooling": "Equal weight per checkpoint and window; paired windows retain all checkpoints",
        "bootstrap": {"kernel": "phase15.draw_indices", "block_windows": BLOCK,
                      "block_minutes": BLOCK * 15, "replicates": DRAWS, "seed": SEED,
                      "test_remainder_excluded_from_resampling": len(y) - usable,
                      "point_metrics_use_all_test_windows": True},
        "elapsed_seconds": time.perf_counter() - started,
    }
    verdict = {"question_a": a, "question_b": b, "limitation": limitation,
               "a_better_than_hard_sign": better_hard, "a_better_than_half": better_half,
               "b_volatility_improves": better_constant}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print("tau  calculator   always_half  hard_sign    constant_sigma  delta (95% CI)")
    for name, row in [*rows.items(), ("pooled", pooled)]:
        print(f"{name:>6} {row['calculator']:.9f} {row['always_half']:.9f} "
              f"{row['hard_sign']:.9f} {row['constant_sigma']:.9f} "
              f"{row['delta_brier']:+.9f} {row['delta_brier_ci95']}")
    print(a, b, limitation, sep="\n", flush=True)


if __name__ == "__main__":
    main()
