#!/usr/bin/env python3.13
"""Phase 22: two PRE-REGISTERED BTC 15-minute questions, one experiment.

Part A: window=61, horizon=15, train/evaluation strides=15, chronological
70/15/15 purged splits, train-only robust scaling. Fit train-only Gaussian
OLS on log-RV with HAR-convention ladders (15,75,330) (1x/5x/22x) and
(5,15,60,240), plus unconditional Gaussian climatology. Report test corr,
normalized NLL/CRPS (also raw log-RV CRPS), and paired delta-NLL versus
climatology with phase-15's 10-anchor-block bootstrap, B=2000, 95% CI.
15m volatility is forecastable iff the better ladder's delta-NLL CI excludes
zero in the ladder's favor. Freeze 'better' as lower VALIDATION NLL, not
test selection; also report both ladders' intervals, without multiplicity claims.

Part B: raw undiscounted close log return over transitions [t,t+15), exactly
log(close[t+15]/close[t]); the same causal 61x6 OHLCV windows flattened to
366 columns, the same train-only robust feature scaling and split anchors.
Matched-capacity ridge (phase-0 alpha grid, selected by validation Gaussian
NLL, train residual variance) and L2 logistic (C=.001,.01,.1,1,10,100,
selected by validation log loss). Both have an unpenalized intercept.
The primary direction control is the one with higher VALIDATION directional
accuracy (ties favor ridge), fixed before test metrics. Report both controls'
test Pearson corr (continuous score vs raw return), strict directional
accuracy (zero-return ties count as misses, as in phase 0), and 10-anchor
block-bootstrap 95% CIs for corr against zero and accuracy against 0.50,
B=2000. Direction is forecastable iff the primary accuracy CI excludes
0.50 upward. Expected NULL, but report either outcome. Also report always-on
long/short underlying-return proxy at zero and 5bps/side (10bps round trip).
This is NOT binary-contract P&L: at 50 cents the relevant statistic is
accuracy/CI, with actual fees, spreads and settlement still unmodeled.

Full stride-15 data for all fits (~36.6x stride-549 volume). No torch training
or optional BNN smoke run: any future smoke must use train_stride=75, seed=0,
HAR3 residual horizons=(15,75,330) via recipe and not be called a result.
config.canonical_vol_15m.json changes canonical horizon to 15, zero strides
resolve to 15; its schema rejects comments. The HAR ladder choice belongs
here, not in that JSON; horizon alone does not reconfigure recipe's RV6
history. No test-tuned configuration or profitability claim.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase22_15m_reconfiguration.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Set before NumPy/SciPy imports; keep this small linear-control run bounded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bayesian_neural.baseline import fit_rv_ols, fit_unconditional_gaussian  # noqa: E402
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import FEATURE_NAMES, prepare_data, read_parquet  # noqa: E402
from bayesian_neural.probability import gaussian_crps_numpy  # noqa: E402
from scripts.phase0_linear_control import (  # noqa: E402
    RIDGE_ALPHAS, design_matrix, gaussian_nll_constant_variance, pearson,
)
from scripts.phase0_target_probe import (  # noqa: E402
    fit_logistic, log_loss, predict_logistic,
)
from scripts.phase15_decision_rule import draw_indices  # noqa: E402

OUT = ROOT / "results" / "phase22"
BLOCK = 10
DRAWS = 2000
SEED = 222026
LADDERS = {"har3_15m": (15, 75, 330), "short4": (5, 15, 60, 240)}
CS = (.001, .01, .1, 1., 10., 100.)


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def nll_elements(mu, y, variance):
    return .5 * (np.log(2 * np.pi * variance) + (y - mu) ** 2 / variance)


def accuracy(score, y):
    return float(np.mean(score * y > 0))


def volatility(data, close):
    y = {s: data.normalizer.normalize_targets(getattr(data, s).targets).astype(float)
         for s in ("train", "validation", "test")}
    climate = fit_unconditional_gaussian(y["train"])
    n = len(y["test"])
    rows = {}
    losses = {}
    for name, horizons in {"climatology": None, **LADDERS}.items():
        if horizons is None:
            mu = np.full(n, climate.mean)
            variance = climate.variance
            val_nll = climate.nll(y["validation"])
            fitted = climate.to_dict()
        else:
            model = fit_rv_ols(close, horizons_bars=horizons,
                               anchors=data.train.end_bar, targets=y["train"])
            mu = model.predict(close, data.test.end_bar)
            variance = model.residual_variance
            val_nll = model.nll(close, data.validation.end_bar, y["validation"])
            fitted = model.to_dict()
        losses[name] = nll_elements(mu, y["test"], variance)
        crps = float(gaussian_crps_numpy(mu, np.full(n, np.sqrt(variance)),
                                         y["test"]).mean())
        rows[name] = {"fit": fitted, "validation_nll_normalized": val_nll,
                      "test_correlation": pearson(mu, y["test"]),
                      "test_nll_normalized": float(losses[name].mean()),
                      "test_crps_normalized": crps,
                      "test_crps_raw_log_rv": crps * data.normalizer.target_scale}
    usable = n // BLOCK * BLOCK
    for name in LADDERS:
        delta = losses[name] - losses["climatology"]
        rng = np.random.default_rng(SEED)
        samples = [float(delta[draw_indices(usable, BLOCK, rng)].mean())
                   for _ in range(DRAWS)]
        rows[name]["delta_nll_vs_climatology"] = float(delta.mean())
        rows[name]["delta_nll_ci95"] = interval(samples)
    best = min(LADDERS, key=lambda name: rows[name]["validation_nll_normalized"])
    return {"arms": rows, "selected_ladder_by_validation_nll": best,
            "forecastable": rows[best]["delta_nll_ci95"][1] < 0,
            "target_scale": data.normalizer.target_scale}


def direction(data, close):
    splits = {s: getattr(data, s) for s in ("train", "validation", "test")}
    x = {s: design_matrix(split.inputs, data.normalizer) for s, split in splits.items()}
    # Float64 close log ratios, not discounted targets or float32 RV labels.
    y = {s: np.log(close[split.target_end_bar] / close[split.end_bar])
         for s, split in splits.items()}
    scale = max(np.std(y["train"]),
                np.subtract(*np.percentile(y["train"], [75, 25])) / 1.3489795003921634,
                1e-8)
    yn = {s: v / scale for s, v in y.items()}
    # Cache sufficient statistics: same augmented-intercept solve as phase 0.
    design = np.column_stack((x["train"], np.ones(len(x["train"]))))
    gram, rhs = design.T @ design, design.T @ yn["train"]
    penalty = np.eye(gram.shape[0])
    penalty[-1, -1] = 0
    ridge_grid = []
    ridge_fits = []
    for alpha in RIDGE_ALPHAS:
        w = np.linalg.solve(gram + alpha * penalty, rhs)
        variance = float(np.mean((yn["train"] - design @ w) ** 2))
        val = x["validation"] @ w[:-1] + w[-1]
        ridge_grid.append({"alpha": alpha, "validation_nll":
                           gaussian_nll_constant_variance(val, yn["validation"], variance)})
        ridge_fits.append(w)
    i = min(range(len(ridge_grid)), key=lambda j: ridge_grid[j]["validation_nll"])
    w = ridge_fits[i]
    scores = {"ridge": {s: x[s] @ w[:-1] + w[-1] for s in ("validation", "test")}}
    del design
    logistic_grid, logistic_fits = [], []
    for c in CS:
        # phase-0 objective uses lam*||w||^2 / n: C=1/(2*lam).
        w = fit_logistic(x["train"], (y["train"] > 0).astype(float), lam=1 / (2 * c))
        p = predict_logistic(w, x["validation"])
        logistic_grid.append({"C": c, "validation_log_loss":
                              log_loss((y["validation"] > 0).astype(float), p)})
        logistic_fits.append(w)
    j = min(range(len(logistic_grid)), key=lambda k: logistic_grid[k]["validation_log_loss"])
    w = logistic_fits[j]
    scores["logistic"] = {s: predict_logistic(w, x[s]) - .5
                          for s in ("validation", "test")}
    primary = max(scores, key=lambda k: accuracy(scores[k]["validation"], y["validation"]))
    n = len(y["test"])
    usable = n // BLOCK * BLOCK
    rows = {}
    for name, split_scores in scores.items():
        score = split_scores["test"]
        rng = np.random.default_rng(SEED + 1)
        acc, corr = [], []
        for _ in range(DRAWS):
            idx = draw_indices(usable, BLOCK, rng)
            acc.append(accuracy(score[idx], y["test"][idx]))
            corr.append(pearson(score[idx], y["test"][idx]))
        sign = np.where(score >= 0, 1., -1.)
        returns = sign * np.expm1(y["test"])
        rows[name] = {
            "selected_hyperparameter": ridge_grid[i] if name == "ridge" else logistic_grid[j],
            "validation_accuracy": accuracy(split_scores["validation"], y["validation"]),
            "test_accuracy": accuracy(score, y["test"]), "accuracy_ci95": interval(acc),
            "test_correlation": pearson(score, y["test"]), "correlation_ci95": interval(corr),
            "underlying_strategy_mean_return_0fees": float(returns.mean()),
            "underlying_strategy_mean_return_10bps_roundtrip": float(returns.mean() - .001),
            "underlying_strategy_mean_bps_0fees": float(returns.mean() * 10000),
            "underlying_strategy_mean_bps_10bps_roundtrip": float(returns.mean() * 10000 - 10),
        }
    return {"controls": rows, "primary_by_validation_accuracy": primary,
            "forecastable": rows[primary]["accuracy_ci95"][0] > .5,
            "ridge_validation_grid": ridge_grid, "logistic_validation_grid": logistic_grid,
            "test_target_positive_rate": float(np.mean(y["test"] > 0)),
            "test_zero_return_count": int(np.sum(y["test"] == 0)),
            "target_scale": float(scale), "train_stride": 15,
            "train_subsample": False,
            "fee_note": "Underlying long/short simple-return proxy, 5bps per side, not binary P&L. "
                        "For Polymarket at 50 cents compare accuracy CI with 0.50; "
                        "actual quotes, spreads, fees and oracle settlement are not tested."}


def main():
    started = time.perf_counter()
    config_path = ROOT / "config.canonical_vol_15m.json"
    config = RunConfig.from_dict(json.loads(config_path.read_text()))
    market = read_parquet(ROOT / "data/processed/btc_training.parquet",
                          exchange="binance", symbol="BTC_USDT")
    data = prepare_data(market, config)
    if data.expected_interval_ns != 60_000_000_000:
        raise ValueError("15 bars must mean 15 minutes")
    counts = {s: len(getattr(data, s)) for s in ("train", "validation", "test")}
    metadata = {"config": config.to_dict(), "split_counts": counts,
                "feature_names": list(FEATURE_NAMES), "bars": market.bars,
                "gap_dropped_examples": dict(data.gap_dropped_examples),
                "bootstrap": {"kernel": "phase15.draw_indices", "block_anchors": BLOCK,
                              "block_minutes": BLOCK * 15, "replicates": DRAWS,
                              "seed_volatility": SEED, "seed_direction": SEED + 1,
                              "test_remainder_excluded_from_resampling": counts["test"] % BLOCK,
                              "point_metrics_use_all_test_anchors": True}}
    OUT.mkdir(parents=True, exist_ok=True)
    vol = volatility(data, market.close)
    (OUT / "volatility_15m.json").write_text(json.dumps({**metadata, **vol}, indent=2) + "\n")
    print("Part A done", flush=True)
    direct = direction(data, market.close)
    (OUT / "direction_null_15m.json").write_text(json.dumps({**metadata, **direct}, indent=2) + "\n")
    ladder = vol["selected_ladder_by_validation_nll"]
    arm = vol["arms"][ladder]
    control = direct["primary_by_validation_accuracy"]
    row = direct["controls"][control]
    implication = (
        "A 15m volatility forecast is not an up/down probability; these controls "
        + ("show a direction edge versus 50 cents, not proven tradable profit."
           if direct["forecastable"] else
           "do not establish an edge for Polymarket up/down contracts at 50 cents.")
    )
    verdict = (
        f"15m volatility forecastable: {'YES' if vol['forecastable'] else 'NO'} "
        f"({ladder}, NLL={arm['test_nll_normalized']:.6f}, "
        f"delta={arm['delta_nll_vs_climatology']:.6f}, CI={arm['delta_nll_ci95']}). "
        f"15m direction forecastable: {'YES' if direct['forecastable'] else 'NO'} "
        f"({control}, accuracy={row['test_accuracy']:.6f}, CI={row['accuracy_ci95']}). "
        f"Polymarket implication: {implication}"
    )
    result = {"verdict": verdict, "volatility_forecastable": vol["forecastable"],
              "direction_forecastable": direct["forecastable"],
              "config_for_15m": str(config_path.relative_to(ROOT)),
              "bnn_smoke": "not run; no torch training", "elapsed_seconds": time.perf_counter() - started,
              "limitations": "BTC historical split only; fixed 150-minute bootstrap blocks; "
                             "no multiple-testing adjustment or live Polymarket validation."}
    (OUT / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
