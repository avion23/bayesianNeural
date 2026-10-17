#!/usr/bin/env python3
"""Phase 11: post-hoc, sampling-free calibration for the analytical BNN.

Question
--------
Phase 9's uncertainty audit found two calibration defects that retraining the
same Gaussian-likelihood model cannot fix, and priced neither:

  * Dispersion: a scalar validation-fit recalibration ``c`` (variance *= c,
    c = mean(z^2) on validation) helps only where the validation and test
    volatility regimes agree.  It HURTS on BTC/ETH raw (+0.016 / +0.018
    test NLL) because validation is a high-volatility slice (val mean z^2
    1.51-1.77 vs test 1.09-1.39), and it does nothing for DOGE's
    time-varying dispersion (+0.0006).
  * Tails: z = (y-mu)/sigma is not N(0,1) anywhere; in-train excess
    kurtosis is +0.66..+3.06 for every arm INCLUDING the OLS baselines.
    The Gaussian likelihood is structurally too thin, and no scale factor
    can repair a shape error.

Phase 11 builds the post-hoc calibration layer on top of FROZEN trained
models (never retraining or modifying the model) and prices both defects.
Every calibration statistic is fit on train-tail or validation data ONLY;
the test split is scored once, never fitted on.

Arms (exact committed wiring, imported from scripts/phase8_multiscale.py):
  raw_f6           raw 6-feature vol BNN, phase-8 ``raw_f6_winner``:
                   kl_weight=0.1, kl_warmup_epochs=0, epochs=100,
                   patience=40, min_epochs=10, gradient_clip=1.0 (winner
                   regime), seeds 0/1/2.  Published BTC 3-seed reference:
                   corr 0.4356 / NLL 1.1951.
  raw_f10          raw framing WITH the four appended log-RV columns
                   (61/549/2745/12078 bars), phase-10 ``raw_f10_skip_off``
                   wiring: winner regime (clip=1.0, lr=3e-3).  NOTE: the
                   phase-11 work order called this arm "clip-fix regime
                   150/1e-2", but the phase-10 addendum numbers it quotes
                   (sigma_cv 1.13, Spearman 0.27, climatology delta -0.65)
                   are the WINNER-regime arm -- the clipfix variant is the
                   phase-8 grid's collapsed arm (seed-0 corr 0.155).  Both
                   wirings are therefore run: this one (phase-10's) is the
                   "live variance" arm the addendum describes, and
  raw_f10_clipfix  is the literal clip-fix variant (clip=150, lr=1e-2)
                   kept so the discrepancy is resolved by data, not by
                   assertion.
  residual_rv6     phase-8 ``residualrv6_f10_clipfix``: the phase-2
                   residual recipe with the residualization baseline
                   swapped to the train-only RV6 OLS (trailing log-RV at
                   61/183/549/1647/2745/12078 bars via
                   ``multi_scale_log_rv_features``), f10 appended inputs,
                   clipfix regime (gradient_clip=150, lr=1e-2), seeds
                   0/1/2.  Published BTC 3-seed reference: corr 0.6784 +/-
                   0.0105, NLL 0.9999 +/- 0.0201.

All arms are evaluated on the ORIGINAL normalized targets (the RV6 OLS
prediction is added back for the residual arm and variances rescaled by the
squared target-scale ratio -- the exact phase-2/8/9 mapping) over
4 assets x 3 seeds.  BTC per-seed references are checked against the
published values (phase-10 asserted the same harness bitwise);
verdict.json records whether they reproduced.

Calibration layer (all post-hoc, applied to per-example (mu, sigma_total)):
  1. Scalar recalibration c (test NLL and mean z^2 per variant):
       none             c=1 (the model as published);
       static_val       c = mean(z^2) over the WHOLE validation split (the
                        phase-9 baseline);
       val_tail25/50    mean(z^2) over the last 25%/50% of VALIDATION
                        anchors (the slice immediately before test);
       train_tail25/50  mean(z^2) over the last 25%/50% of TRAIN anchors;
       train_ewma250/1000  terminal EWMA of the train z^2 sequence
                        (halflife in anchors; a discounted train-tail
                        estimate).
     Question: does any regime-matched variant beat BOTH static_val and
     none exactly where static_val failed (BTC/ETH raw)?  "Best" labels
     in the artifacts are selected on test and are descriptive diagnoses
     of the variant CLASS, not deployment selectors.
  2. Split-conformal central intervals (50/80/95%): nonconformity score
     |z| on VALIDATION; finite-sample quantile q = the ceil((n+1)*p)-th
     smallest validation score; interval = mu +/- q*sigma.  Test marginal
     coverage and mean width are reported next to the plain Gaussian
     interval (z_{(1+p)/2}*sigma).  Conformalizing after any scalar c is
     the identical interval (the quantile of |z|/sqrt(c) times sqrt(c)
     is the quantile of |z|), so conformal SUBSUMES static dispersion
     correction for coverage.  Honest scope: conformal fixes MARGINAL
     coverage only -- not conditional calibration, not NLL.  A per-time-
     decile coverage probe on test is included to show the conditional
     non-fix.
  3. Tail quantification:
       (a) Student-t fits (scipy MLE, free loc/scale/df) to VALIDATION z
           and to TRAIN z; test NLL of the t-recalibrated predictive:
           t_moment -- the validation-fitted t standardized back to mean
           0/variance 1 (df>2 guard), so the predictive keeps
           (mu, sigma^2) exactly and only the tail shape changes (a
           monotone recalibration preserving the moments); the same
           standardization applied to the TRAIN-fitted t prices the
           in-train kurtosis where phase 9 found it; t_full -- the raw
           validation-fitted t (absorbs location and scale too,
           conflating tails with dispersion).
       (b) empirical: test log-likelihood of test z under a Gaussian-kde
           (Scott's rule) fit to validation z -- a smoothed surrogate for
           "the true z-density", not a guarantee (its tails are still
           Gaussian-decaying).
     The residual NLL gap (model NLL minus the RV6 OLS Gaussian reference,
     the strongest Gaussian attainable on these anchors; the HAR gap is
     included for phase-9 comparability) is split into a dispersion share
     (static-c recovery) and a tail share (moment-preserving t recovery).
     The two shares are gains measured separately against the same gap and
     are NOT additive.

Outputs: results/phase11/{recalibration,conformal,tails,verdict}.json.
Determinism: train_model seeds python/numpy/torch per config.seed and
enables deterministic algorithms (num_threads=1, the phase-8 convention);
every calibration fit is closed-form NumPy/scipy.  Source hashes are taken
at start and end so concurrent edits to shared files are detectable.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase11_calibration.py
     [--assets btc,ethusdt,bnbusdt,dogeusdt] [--out results/phase11]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import (  # noqa: E402
    gaussian_kde,
    kurtosis,
    norm,
    skew,
    t as student_t,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Reuse the committed wiring by import (never copy, never modify).
import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import scripts.phase8_multiscale as phase8  # noqa: E402  (read-only import)

from bayesian_neural.data import prepare_data  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    predict_split,
    train_model,
)

RESULTS_DIR = REPO_ROOT / "results" / "phase11"
BATCH_SIZE = phase8.BATCH_SIZE
CPU = torch.device("cpu")
SPLITS = ("train", "validation", "test")
COVERAGE_LEVELS = (50.0, 80.0, 95.0)
N_TIME_DECILES = 10
TAIL_FRACTIONS: dict[str, float] = {"tail25": 0.25, "tail50": 0.50}
EWMA_HALFLIFES = (250, 1000)
STATIC_VARIANT = "static_val"
NOCAL_VARIANT = "none"
REGIME_VARIANTS = (
    "val_tail25",
    "val_tail50",
    "train_tail25",
    "train_tail50",
    "train_ewma250",
    "train_ewma1000",
)
HURT_EPSILON = 1e-6
REPRO_ATOL = 1e-9

ARMS: dict[str, dict[str, Any]] = {
    "raw_f6": {
        "kind": "raw",
        "feature_set": "f6",
        "regime": "winner",
        "wiring": "phase-8 raw_f6_winner (raw 6-feature BNN, winner regime)",
    },
    "raw_f10": {
        "kind": "raw",
        "feature_set": "f10",
        "regime": "winner",
        "wiring": (
            "phase-10 raw_f10_skip_off (raw f10, winner regime; the "
            "'live variance' arm of the phase-10 addendum)"
        ),
    },
    "raw_f10_clipfix": {
        "kind": "raw",
        "feature_set": "f10",
        "regime": "clipfix",
        "wiring": (
            "phase-8 grid raw_f10_clipfix (the work order's literal "
            "clip-fix reading; phase-8 found it collapsed at seed 0)"
        ),
    },
    "residual_rv6": {
        "kind": "residual",
        "feature_set": "f10",
        "regime": "clipfix",
        "residual_baseline": "rv6",
        "wiring": "phase-8 residualrv6_f10_clipfix (the flagship recipe)",
    },
}

# Published committed-model numbers for the BTC reproduction gate.
# raw_f6 / residual_rv6 per-seed: results/phase8/final_comparison.json
# (configs[*].seeds[*].test; residual rows are the mapped-to-original-
# targets values).  raw_f10 seed 0: the phase-8 grid rows raw_f10_winner /
# raw_f10_clipfix (the grid ran seed 0; phase-10 re-ran the same wiring).
# raw_f10 3-seed summaries: results/phase10/raw_arm_check.json.
PUBLISHED_BTC: dict[str, Any] = {
    "raw_f6": {
        "per_seed": {
            "0": {"correlation": 0.4220362607495732,
                  "nll": 1.1908854364190165},
            "1": {"correlation": 0.4215163185523723,
                  "nll": 1.178112693116738},
            "2": {"correlation": 0.4632895702262779,
                  "nll": 1.2164218091491514},
        },
        "mean": {"correlation": 0.43561404984274116,
                 "nll": 1.1951399795616353},
    },
    "raw_f10": {
        "per_seed": {
            "0": {"correlation": 0.2981514935849952,
                  "nll": 1.3122441110159468},
        },
        "mean": {"correlation": 0.30990447625081735,
                 "nll": 1.2682741129515578},
        "std": {"correlation": 0.017340558811772423,
                "nll": 0.04625720304561212},
        "best_epochs": {"0": 5, "1": 6, "2": 7},
        "source": "results/phase10/raw_arm_check.json arms.raw_f10_skip_off",
    },
    "raw_f10_clipfix": {
        "per_seed": {
            "0": {"correlation": 0.15455224224631,
                  "nll": 1.3369084084407032},
        },
        "source": "results/phase8/feature_grid.json runs.raw_f10_clipfix",
    },
    "residual_rv6": {
        "per_seed": {
            "0": {"correlation": 0.6819091399314234,
                  "nll": 1.0019681124130022},
            "1": {"correlation": 0.68671140089181,
                  "nll": 0.9789093091137427},
            "2": {"correlation": 0.6665706858766481,
                  "nll": 1.018907282992165},
        },
        "mean": {"correlation": 0.6783970755666272,
                 "nll": 0.9999282348396367},
    },
}

PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "scripts/phase8_multiscale.py",
    "scripts/phase11_calibration.py",
    "bayesian_neural/data.py",
    "bayesian_neural/baseline.py",
    "bayesian_neural/training.py",
    "bayesian_neural/evaluation.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/probability.py",
)


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuples to plain JSON types."""
    if isinstance(value, np.ndarray):
        return [sanitize(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict[str, Any]:
    import scipy

    hashes: dict[str, str] = {}
    for relative in PROVENANCE_FILES:
        absolute = REPO_ROOT / relative
        hashes[relative] = sha256(absolute) if absolute.exists() else "MISSING"
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance must never fail a run
        pass
    return {
        "git_head": commit,
        "git_note": "run is uncommitted work; hashes pin the exact sources",
        "source_sha256": hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK", ""),
        },
        "seeds": list(phase8.SEEDS),
        "batch_size": BATCH_SIZE,
    }


def summarize_seeds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std over seed rows; nested dicts recurse.

    Lists of equal-length numbers are averaged element-wise (time-decile
    coverages); any other leaf (str/bool/None/ragged list) passes through
    from the first seed.
    """
    if not rows:
        return {}

    def walk(items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, dict):
            return {key: walk([item[key] for item in items]) for key in first}
        if isinstance(first, (list, tuple)):
            if all(
                isinstance(row, (int, float)) and not isinstance(row, bool)
                for item in items
                for row in item
            ) and len({len(item) for item in items}) == 1:
                array = np.asarray(items, dtype=np.float64)
                std = array.std(axis=0, ddof=1) if len(items) > 1 else None
                return {
                    "mean": array.mean(axis=0).tolist(),
                    "std": None if std is None else std.tolist(),
                }
            return first
        if first is None or isinstance(first, (str, bool)):
            return first
        values = np.asarray([float(item) for item in items], dtype=np.float64)
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        return {"mean": float(values.mean()), "std": std}

    return walk(rows)


def collapse_means(block: Any) -> Any:
    """Reduce a {"mean","std"} tree to its means (verdict table view)."""
    if isinstance(block, dict):
        if set(block) == {"mean", "std"}:
            return block["mean"]
        return {key: collapse_means(value) for key, value in block.items()}
    return block


# --------------------------------------------------------------------------- #
# Numeric helpers (plain numpy/scipy; z lives in normalized target units)
# --------------------------------------------------------------------------- #
def gaussian_nll(err: np.ndarray, variance: np.ndarray) -> float:
    """Mean Gaussian NLL from residuals and predictive variances."""
    return float(
        np.mean(0.5 * (np.log(2.0 * np.pi * variance) + err**2 / variance))
    )


def z_scores(err: np.ndarray, variance: np.ndarray) -> np.ndarray:
    return err / np.sqrt(variance)


def z_stats(z: np.ndarray) -> dict[str, Any]:
    return {
        "n": int(len(z)),
        "mean": float(np.mean(z)),
        "std": float(np.std(z)),
        "skew": float(skew(z, bias=False)),
        "excess_kurtosis": float(kurtosis(z, fisher=True, bias=False)),
        "mean_square": float(np.mean(z * z)),
    }


def tail_window(values: np.ndarray, fraction: float) -> np.ndarray:
    count = max(1, int(len(values) * fraction))
    return values[-count:]


def ewma_terminal(values: np.ndarray, halflife: float) -> float:
    """Terminal EWMA of a chronological series (initialized at values[0]).

    Exactly the recursion s_0 = x_0, s_k = (1-decay) x_k + decay s_{k-1}
    unrolled: weight decay^(n-1) on the first element and (1-decay) *
    decay^(n-1-i) on the rest; the weights sum to 1.
    """
    decay = float(np.exp(-np.log(2.0) / halflife))
    size = len(values)
    weights = (1.0 - decay) * decay ** np.arange(size - 1, -1, -1)
    weights[0] /= 1.0 - decay  # x_0 carries the full initialization weight
    return float(weights @ values)


def fit_calibration_constants(
    train_z: np.ndarray, validation_z: np.ndarray
) -> dict[str, dict[str, Any]]:
    """Fit every scalar-recalibration candidate on non-test data only.

    ``c`` multiplies the total predictive variance; each entry records
    the fitted value, the window it was fit on, and the window size so
    the split discipline is auditable in the artifacts.
    """
    fits: dict[str, dict[str, Any]] = {
        NOCAL_VARIANT: {"c": 1.0, "fit_split": "n/a", "n_fit": 0},
        STATIC_VARIANT: {
            "c": float(np.mean(validation_z**2)),
            "fit_split": "validation (whole)",
            "n_fit": int(len(validation_z)),
        },
    }
    for label, fraction in TAIL_FRACTIONS.items():
        window = tail_window(validation_z, fraction)
        fits[f"val_{label}"] = {
            "c": float(np.mean(window**2)),
            "fit_split": f"validation (last {fraction:.0%})",
            "n_fit": int(len(window)),
        }
        window = tail_window(train_z, fraction)
        fits[f"train_{label}"] = {
            "c": float(np.mean(window**2)),
            "fit_split": f"train (last {fraction:.0%})",
            "n_fit": int(len(window)),
        }
    for halflife in EWMA_HALFLIFES:
        fits[f"train_ewma{halflife}"] = {
            "c": ewma_terminal(train_z**2, halflife),
            "fit_split": f"train (EWMA halflife={halflife} anchors)",
            "n_fit": int(len(train_z)),
        }
    for entry in fits.values():
        entry["c"] = float(max(entry["c"], np.finfo(np.float64).tiny))
    return fits


def recalibration_block(
    train_err: np.ndarray,
    train_variance: np.ndarray,
    val_err: np.ndarray,
    val_variance: np.ndarray,
    test_err: np.ndarray,
    test_variance: np.ndarray,
) -> dict[str, Any]:
    """Fit all c variants on train/validation, score all on test once."""
    fits = fit_calibration_constants(
        z_scores(train_err, train_variance),
        z_scores(val_err, val_variance),
    )
    variants: dict[str, Any] = {}
    for name, entry in fits.items():
        variance = test_variance * entry["c"]
        variants[name] = {
            **entry,
            "test_nll": gaussian_nll(test_err, variance),
            "test_mean_z_square": float(np.mean(test_err**2 / variance)),
        }
    best = min(variants, key=lambda name: variants[name]["test_nll"])
    best_regime = min(REGIME_VARIANTS,
                      key=lambda name: variants[name]["test_nll"])
    return {
        "variants": variants,
        "best_variant_by_test_nll_descriptive": best,
        "best_regime_matched_variant_by_test_nll_descriptive": best_regime,
        "selection_note": (
            "best-* labels are selected ON TEST and diagnose the variant "
            "class only; a deployed selector would have to be chosen on "
            "validation, which cannot distinguish the regime variants "
            "here (they are all validation/train-tail statistics)"
        ),
    }


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample split-conformal quantile ('higher' order statistic).

    The central interval mu +/- q*sigma covers a new exchangeable point
    with probability at least ``level`` because the quantile index is
    ceil((n+1)*level), not n*level; when the index would exceed n the
    largest score is used (coverage 1.0, uninformative interval).
    """
    ordered = np.sort(scores)
    rank = int(np.ceil((len(ordered) + 1) * level / 100.0))
    rank = min(max(rank, 1), len(ordered))
    return float(ordered[rank - 1])


def conformal_block(
    val_z: np.ndarray,
    test_err: np.ndarray,
    test_variance: np.ndarray,
    target_scale: float,
) -> dict[str, Any]:
    """Split-conformal central intervals from validation |z|, scored on test."""
    val_scores = np.abs(val_z)  # the nonconformity score
    test_sigma = np.sqrt(test_variance)
    test_z = test_err / test_sigma
    levels: dict[str, Any] = {}
    for level in COVERAGE_LEVELS:
        q = conformal_quantile(val_scores, level)
        critical = float(norm.ppf(0.5 + level / 200.0))
        conformal_covered = float(np.mean(np.abs(test_z) <= q))
        gaussian_covered = float(np.mean(np.abs(test_z) <= critical))
        conformal_width = float(np.mean(2.0 * q * test_sigma))
        gaussian_width = float(np.mean(2.0 * critical * test_sigma))
        levels[f"{level:g}"] = {
            "nominal": level / 100.0,
            "n_calibration": int(len(val_z)),
            "conformal_quantile_q": q,
            "gaussian_quantile": critical,
            "conformal_coverage": conformal_covered,
            "conformal_coverage_error": conformal_covered - level / 100.0,
            "gaussian_coverage": gaussian_covered,
            "gaussian_coverage_error": gaussian_covered - level / 100.0,
            "conformal_mean_width_normalized": conformal_width,
            "gaussian_mean_width_normalized": gaussian_width,
            "conformal_mean_width_raw_return": conformal_width * target_scale,
            "width_ratio_conformal_over_gaussian": (
                conformal_width / gaussian_width if gaussian_width > 0 else None
            ),
            "finite_sample_upper_bound_coverage": (
                level / 100.0 + 1.0 / (len(val_z) + 1.0)
            ),
        }
    # Honesty probe: marginal coverage says nothing about conditional
    # coverage.  Split the test period into deciles and re-measure the 95%
    # conformal coverage per decile; sigma is nearly constant for the
    # residual arm, so any spread here is pure conditional miscalibration.
    q95 = levels["95"]["conformal_quantile_q"]
    deciles = [
        float(np.mean(np.abs(bucket_z) <= q95))
        for bucket_z in np.array_split(test_z, N_TIME_DECILES)
    ]
    return {
        "score": "validation |z| (sigma-standardized absolute residual)",
        "levels": levels,
        "coverage_by_test_time_decile_95": {
            "coverages": deciles,
            "spread_max_minus_min": float(max(deciles) - min(deciles)),
        },
        "scope_note": (
            "split conformal guarantees MARGINAL coverage only (>= nominal "
            "under exchangeability, upper bound nominal + 1/(n+1) in "
            "expectation); it does not deliver conditional calibration and "
            "does not change the NLL of the underlying Gaussian predictive"
        ),
    }


def fit_student_t(z: np.ndarray) -> dict[str, float | None]:
    """MLE Student-t fit (df, loc, scale) of validation z via scipy."""
    try:
        df, loc, scale = student_t.fit(z)
    except Exception:  # noqa: BLE001 - a failed fit must not kill the run
        try:
            df, loc, scale = student_t.fit(z, floc=0.0)
        except Exception:  # noqa: BLE001
            return {"df": None, "loc": None, "scale": None}
    result = {"df": float(df), "loc": float(loc), "scale": float(scale)}
    if not all(np.isfinite(value) for value in result.values()):
        return {"df": None, "loc": None, "scale": None}
    return result


def t_moment_logpdf(z: np.ndarray, df: float) -> np.ndarray:
    """Log-density of a t_df standardized back to mean 0, variance 1.

    If T is standard t_df then shrink = sqrt((df-2)/df) makes shrink*T
    unit-variance, so the predictive built from this density keeps
    (mu, sigma^2) exactly and changes only the tail shape.  Requires
    df > 2 (the variance of t_df is infinite otherwise).
    """
    shrink = float(np.sqrt((df - 2.0) / df))
    return student_t.logpdf(z / shrink, df) - np.log(shrink)


def t_full_logpdf(
    z: np.ndarray, df: float, loc: float, scale: float
) -> np.ndarray:
    """Log-density of the raw fitted t (location and scale absorbed)."""
    return student_t.logpdf((z - loc) / scale, df) - np.log(scale)


def nll_from_logpdf(log_density_z: np.ndarray, sigma: np.ndarray) -> float:
    """NLL in normalized units: p(y) = f(z)/sigma with z = (y-mu)/sigma.

    The Jacobian contributes +log(sigma) (NOT -log): predictive NLL =
    mean(log sigma - log f(z)).
    """
    return float(np.mean(np.log(sigma) - log_density_z))


def tails_block(
    train_err: np.ndarray,
    train_variance: np.ndarray,
    val_err: np.ndarray,
    val_variance: np.ndarray,
    test_err: np.ndarray,
    test_variance: np.ndarray,
    references: dict[str, float],
) -> dict[str, Any]:
    """Price the tail misspecification against the same-split Gaussian."""
    test_sigma = np.sqrt(test_variance)
    test_z = test_err / test_sigma
    nll_none = gaussian_nll(test_err, test_variance)
    static = fit_calibration_constants(
        z_scores(train_err, train_variance), z_scores(val_err, val_variance)
    )[STATIC_VARIANT]
    nll_static = gaussian_nll(test_err, test_variance * static["c"])

    val_z = z_scores(val_err, val_variance)
    train_z = z_scores(train_err, train_variance)
    fit = fit_student_t(val_z)
    train_fit = fit_student_t(train_z)
    t_moment_nll = t_full_nll = kde_nll = t_train_moment_nll = None
    if fit["df"] is not None and fit["df"] > 2.0:
        t_moment_nll = nll_from_logpdf(
            t_moment_logpdf(test_z, fit["df"]), test_sigma
        )
        t_full_nll = nll_from_logpdf(
            t_full_logpdf(test_z, fit["df"], fit["loc"], fit["scale"]),
            test_sigma,
        )
    if train_fit["df"] is not None and train_fit["df"] > 2.0:
        # The in-train heavy tail (phase 9's kurtosis signature) priced
        # where it was found: a train-fitted moment-preserving t, scored
        # on test.  Same (mu, sigma^2); only the tail shape changes.
        t_train_moment_nll = nll_from_logpdf(
            t_moment_logpdf(test_z, train_fit["df"]), test_sigma
        )
    try:
        kde = gaussian_kde(val_z)
        kde_nll = nll_from_logpdf(kde.logpdf(test_z), test_sigma)
    except Exception:  # noqa: BLE001 - a failed kde must not kill the run
        kde_nll = None

    def gain(value: float | None) -> float | None:
        return None if value is None else nll_none - value

    tail_gain = gain(t_moment_nll)
    dispersion_gain = nll_none - nll_static
    gap_rv6 = nll_none - references["rv6_ols_test_nll"]
    gap_har = nll_none - references["har_rv_ols_test_nll"]

    def shares(gap: float) -> dict[str, float | None]:
        return {
            "gap": gap,
            "tail_share_pct": (
                100.0 * tail_gain / gap
                if tail_gain is not None and gap > 0
                else None
            ),
            "dispersion_share_pct": (
                100.0 * dispersion_gain / gap if gap > 0 else None
            ),
        }

    return {
        "validation_t_fit": {
            **fit,
            "method": "scipy.stats.t.fit MLE, free loc/scale/df, on validation z",
        },
        "train_t_fit": {
            **train_fit,
            "method": "scipy.stats.t.fit MLE, free loc/scale/df, on train z",
        },
        "predictive_nll": {
            "gaussian_no_calibration": nll_none,
            "gaussian_static_val_c": nll_static,
            "t_moment_preserving": t_moment_nll,
            "t_moment_preserving_train_fit": t_train_moment_nll,
            "t_full_fitted": t_full_nll,
            "empirical_kde_validation_z": kde_nll,
        },
        "gains_vs_no_calibration": {
            "static_val_c_dispersion": dispersion_gain,
            "t_moment_preserving_tails": tail_gain,
            "t_moment_train_fit_tails": gain(t_train_moment_nll),
            "t_full_fitted_tails_and_dispersion": gain(t_full_nll),
            "empirical_kde": gain(kde_nll),
        },
        "gap_vs_references": {
            "rv6_ols_gaussian": {
                "reference_nll": references["rv6_ols_test_nll"],
                **shares(gap_rv6),
            },
            "har_rv_ols_gaussian": {
                "reference_nll": references["har_rv_ols_test_nll"],
                **shares(gap_har),
            },
        },
        "shares_note": (
            "tail and dispersion shares are separate gains over the same "
            "gap, not additive decomposition components; a negative gap "
            "(model already below the reference) voids the percentage"
        ),
    }


# --------------------------------------------------------------------------- #
# Per-example prediction collection (the exact phase-2/8/9 mappings)
# --------------------------------------------------------------------------- #
def collect_raw_arrays(
    result, data, split_name: str
) -> dict[str, np.ndarray]:
    """Per-example (mu, variance, target) for a raw arm, normalized units."""
    split = getattr(data, split_name)
    inputs, target = _normalized_tensors(split, data)
    predictions = predict_split(result.model, inputs, target, BATCH_SIZE, CPU)
    return {
        "mu": predictions.location.astype(np.float64),
        "variance": predictions.total_variance.astype(np.float64),
        "target": predictions.target.astype(np.float64),
    }


def collect_residual_arrays(
    result, prepared, residual_data, rv6_predictions, split_name: str
) -> dict[str, np.ndarray]:
    """Residual arm mapped back to ORIGINAL normalized targets.

    Mirrors phase2.evaluate_residual_model / phase-9 make_predictor exactly:
    RV6-OLS prediction added back, variances rescaled by scale**2 with
    scale = residual_target_scale / original_target_scale.
    """
    original_split = getattr(prepared, split_name)
    residual_split = getattr(residual_data, split_name)
    inputs, _ = _normalized_tensors(residual_split, residual_data)
    target = np.asarray(
        prepared.normalizer.normalize_targets(original_split.targets),
        dtype=np.float32,
    )
    predictions = predict_split(
        result.model, inputs, torch.from_numpy(target), BATCH_SIZE, CPU
    )
    scale = (
        residual_data.normalizer.target_scale / prepared.normalizer.target_scale
    )
    return {
        "mu": rv6_predictions[split_name] + predictions.location * scale,
        "variance": predictions.total_variance * scale**2,
        "target": target.astype(np.float64),
    }


# --------------------------------------------------------------------------- #
# Per-asset harness
# --------------------------------------------------------------------------- #
ASSET_SPECS: dict[str, dict[str, Any]] = {
    "btc": {
        "label": "BTCUSDT",
        "kind": "parquet",
        "path": phase8.DATA_PATH,
        "exchange": phase8.EXCHANGE,
        "symbol": phase8.SYMBOL,
    },
    **phase5.ASSETS,
}


def arm_config(arm: dict[str, Any], seed: int):
    """Exact phase-8/10 config construction for one (arm, seed)."""
    overrides: dict[str, Any] = dict(phase8.REGIMES[arm["regime"]])
    overrides["input_features"] = (
        len(phase8.FEATURE_SETS[arm["feature_set"]]) + 6
    )
    return phase8.base_config(seed=seed, **overrides)


def reproduction_entry(
    arm_name: str, seed: int, observed: dict[str, float], best_epoch: int
) -> dict[str, Any]:
    """Compare one BTC run against the published per-seed reference."""
    published = PUBLISHED_BTC[arm_name]
    per_seed = published.get("per_seed", {}).get(str(seed))
    entry: dict[str, Any] = {"seed": seed, "observed": dict(observed)}
    if per_seed is None:
        entry["reference"] = "none published for this seed"
        entry["matches"] = None
        return entry
    entry["reference"] = dict(per_seed)
    entry["best_epoch_observed"] = best_epoch
    entry["abs_diff"] = {
        "correlation": abs(observed["correlation"] - per_seed["correlation"]),
        "nll": abs(observed["nll"] - per_seed["nll"]),
    }
    entry["matches"] = bool(
        entry["abs_diff"]["correlation"] <= REPRO_ATOL
        and entry["abs_diff"]["nll"] <= REPRO_ATOL
    )
    return entry


def seed_mean_check(
    arm_name: str, correlations: list[float], nlls: list[float]
) -> dict[str, Any]:
    """Compare the 3-seed means (and stds when published) at full precision."""
    published = PUBLISHED_BTC[arm_name]
    expected_mean = published.get("mean")
    if expected_mean is None:
        return {"checked": False}
    observed_mean = {
        "correlation": float(np.mean(correlations)),
        "nll": float(np.mean(nlls)),
    }
    entry: dict[str, Any] = {
        "checked": True,
        "observed_mean": observed_mean,
        "expected_mean": dict(expected_mean),
        "abs_diff": {
            key: abs(observed_mean[key] - expected_mean[key])
            for key in observed_mean
        },
    }
    expected_std = published.get("std")
    if expected_std is not None:
        observed_std = {
            "correlation": float(np.std(correlations, ddof=1)),
            "nll": float(np.std(nlls, ddof=1)),
        }
        entry["observed_std"] = observed_std
        entry["expected_std"] = dict(expected_std)
        entry["abs_diff"]["std_correlation"] = abs(
            observed_std["correlation"] - expected_std["correlation"]
        )
        entry["abs_diff"]["std_nll"] = abs(
            observed_std["nll"] - expected_std["nll"]
        )
    entry["matches"] = bool(
        all(value <= REPRO_ATOL for value in entry["abs_diff"].values())
    )
    return entry


def run_asset(asset_key: str) -> dict[str, Any]:
    """Train every arm x seed on one asset and run the calibration layer."""
    spec = ASSET_SPECS[asset_key]
    print(f"=== {spec['label']} ===", flush=True)
    market, loader_notes = phase5.load_market(spec)
    prepared = prepare_data(market, phase8.base_config())
    bank = phase8.DataBank(market, prepared)
    target_scale = float(prepared.normalizer.target_scale)

    # Deterministic linear references for the tail-gap denominators.
    _har_model, har_rows = phase2.evaluate_har(market, prepared)
    rv6_ols = phase8.fit_rv_ols(market.close, phase8.FEATURE_SETS["f12"],
                                prepared)
    references = {
        "har_rv_ols_test_nll": float(
            har_rows["test"]["gaussian_nll_normalized"]
        ),
        "rv6_ols_test_nll": float(
            rv6_ols["rows"]["test"]["gaussian_nll_normalized"]
        ),
        "har_rv_ols_test_correlation": float(har_rows["test"]["correlation"]),
        "rv6_ols_test_correlation": float(
            rv6_ols["rows"]["test"]["correlation"]
        ),
    }
    print(
        f"  splits train={len(prepared.train)} "
        f"validation={len(prepared.validation)} test={len(prepared.test)}; "
        f"HAR nll {references['har_rv_ols_test_nll']:.4f}, "
        f"RV6 OLS nll {references['rv6_ols_test_nll']:.4f}",
        flush=True,
    )

    arms: dict[str, Any] = {}
    reproduction: dict[str, Any] = {}
    for arm_name, arm in ARMS.items():
        seed_rows: dict[str, Any] = {}
        correlations: list[float] = []
        nlls: list[float] = []
        for seed in phase8.SEEDS:
            config = arm_config(arm, seed)
            started = time.perf_counter()
            if arm["kind"] == "raw":
                result = train_model(
                    config, bank.raw(arm["feature_set"]),
                    close=bank.market.close,
                )
                residual_data = rv6_predictions = None
            else:
                residual_data, rv6_predictions, _ = bank.residual_vs(
                    arm["feature_set"], phase8.FEATURE_SETS["f12"]
                )
                result = train_model(
                    config, residual_data, close=bank.market.close
                )
            seconds = time.perf_counter() - started

            arrays = {}
            for split in SPLITS:
                if arm["kind"] == "raw":
                    arrays[split] = collect_raw_arrays(
                        result, bank.raw(arm["feature_set"]), split
                    )
                else:
                    arrays[split] = collect_residual_arrays(
                        result, prepared, residual_data, rv6_predictions,
                        split,
                    )
            errors = {
                split: arrays[split]["target"] - arrays[split]["mu"]
                for split in SPLITS
            }
            z_context = {
                split: z_stats(
                    z_scores(errors[split], arrays[split]["variance"])
                )
                for split in SPLITS
            }
            recal = recalibration_block(
                errors["train"], arrays["train"]["variance"],
                errors["validation"], arrays["validation"]["variance"],
                errors["test"], arrays["test"]["variance"],
            )
            conf = conformal_block(
                z_scores(errors["validation"],
                         arrays["validation"]["variance"]),
                errors["test"], arrays["test"]["variance"], target_scale,
            )
            tails = tails_block(
                errors["train"], arrays["train"]["variance"],
                errors["validation"], arrays["validation"]["variance"],
                errors["test"], arrays["test"]["variance"], references,
            )

            observed = {
                "correlation": float(
                    np.corrcoef(
                        arrays["test"]["mu"], arrays["test"]["target"]
                    )[0, 1]
                ),
                "nll": tails["predictive_nll"]["gaussian_no_calibration"],
            }
            # The reproduction gate must use the exact phase-8 metric path.
            if asset_key == "btc":
                if arm["kind"] == "residual":
                    mapped = phase2.evaluate_residual_model(
                        result, bank.prepared, residual_data,
                        rv6_predictions, "test",
                    )
                    observed = {
                        "correlation": mapped["correlation"],
                        "nll": mapped["gaussian_nll_normalized"],
                    }
                reproduction.setdefault(arm_name, {})[str(seed)] = (
                    reproduction_entry(
                        arm_name, seed, observed, int(result.best_epoch)
                    )
                )
            correlations.append(observed["correlation"])
            nlls.append(observed["nll"])

            t_df = tails["validation_t_fit"]["df"]
            seed_rows[str(seed)] = {
                "best_epoch": int(result.best_epoch),
                "duration_seconds": seconds,
                "test_correlation_descriptive": observed["correlation"],
                "test_nll_descriptive": observed["nll"],
                "z_context": z_context,
                "recalibration": recal,
                "conformal": conf,
                "tails": tails,
            }
            print(
                f"  {arm_name} seed {seed}: best_epoch={result.best_epoch} "
                f"test_corr={observed['correlation']:.4f} "
                f"test_nll={observed['nll']:.4f} "
                f"static_c={recal['variants'][STATIC_VARIANT]['c']:.3f} "
                f"t_df={t_df if t_df is not None else float('nan'):.1f} "
                f"({seconds:.1f}s)",
                flush=True,
            )
        if asset_key == "btc":
            reproduction[arm_name]["seed_mean_check"] = seed_mean_check(
                arm_name, correlations, nlls
            )
        arms[arm_name] = {
            "arm": dict(arm),
            "config_view": phase8.config_view(arm_config(arm, 0)),
            "seeds": seed_rows,
            "seed_summary": {
                section: summarize_seeds(
                    [row[section] for row in seed_rows.values()]
                )
                for section in ("z_context", "recalibration", "conformal",
                                "tails")
            },
        }

    return {
        "asset": spec["label"],
        "loader_notes": loader_notes,
        "target_scale": target_scale,
        "split_sizes": {
            name: int(len(getattr(prepared, name))) for name in SPLITS
        },
        "linear_references": {
            "har_rv_ols": {
                "test": har_rows["test"],
                "note": "3-column HAR-RV OLS, variance = train residual MSE",
            },
            "rv6_ols_6column": {
                "test": rv6_ols["rows"]["test"],
                "coefficients": rv6_ols["coefficients"],
                "train_residual_variance_normalized": rv6_ols[
                    "train_residual_variance_normalized"
                ],
                "note": "6-column RV-ladder OLS on the identical anchors",
            },
        },
        "arms": arms,
        "reproduction": reproduction,
    }


# --------------------------------------------------------------------------- #
# Document projection (each deliverable JSON carries only its own sections)
# --------------------------------------------------------------------------- #
def project_assets(
    assets: dict[str, Any], sections: tuple[str, ...]
) -> dict[str, Any]:
    return {
        asset_key: {
            "asset": payload["asset"],
            "target_scale": payload["target_scale"],
            "split_sizes": payload["split_sizes"],
            "linear_references": payload["linear_references"],
            "arms": {
                arm_name: {
                    "arm": arm_payload["arm"],
                    "config_view": arm_payload["config_view"],
                    "seeds": {
                        seed: {
                            section: row[section]
                            for section in sections
                        }
                        for seed, row in arm_payload["seeds"].items()
                    },
                    "seed_summary": {
                        section: arm_payload["seed_summary"][section]
                        for section in sections
                    },
                }
                for arm_name, arm_payload in payload["arms"].items()
            },
        }
        for asset_key, payload in assets.items()
    }


# --------------------------------------------------------------------------- #
# Verdict table
# --------------------------------------------------------------------------- #
def verdict_cell(arm_payload: dict[str, Any]) -> dict[str, Any]:
    """One arm x asset verdict row from seed-mean blocks."""
    summary = arm_payload["seed_summary"]
    recal = collapse_means(summary["recalibration"])
    conf = collapse_means(summary["conformal"])
    tails = collapse_means(summary["tails"])
    z_summary = collapse_means(summary["z_context"])
    variants = recal["variants"]
    nocal = variants[NOCAL_VARIANT]["test_nll"]
    static = variants[STATIC_VARIANT]

    regime_nll = {name: variants[name]["test_nll"] for name in REGIME_VARIANTS}
    best_regime = min(regime_nll, key=regime_nll.get)
    best_regime_delta = regime_nll[best_regime] - nocal
    static_delta = static["test_nll"] - nocal

    gains = tails["gains_vs_no_calibration"]
    gap = tails["gap_vs_references"]["rv6_ols_gaussian"]
    t_gain = gains["t_moment_preserving_tails"]
    flags: list[str] = []
    if static_delta > HURT_EPSILON:
        flags.append("static_val_c_HURTS_test_nll")
    if best_regime_delta > HURT_EPSILON:
        flags.append("best_regime_c_HURTS_test_nll")
    if t_gain is not None and t_gain < -HURT_EPSILON:
        flags.append("t_moment_HURTS_test_nll")
    for level in ("50", "80", "95"):
        error = conf["levels"][level]["conformal_coverage_error"]
        if abs(error) > 0.05:
            flags.append(f"conformal_coverage_{level}_off_by_{error:+.3f}")

    tail_share = gap["tail_share_pct"]
    dispersion_share = gap["dispersion_share_pct"]
    if tail_share is None and dispersion_share is None:
        dominant = "none (gap already non-positive)"
    elif tail_share is None:
        dominant = "dispersion"
    elif dispersion_share is None or tail_share >= dispersion_share:
        dominant = "tails"
    else:
        dominant = "dispersion"

    return {
        "test_nll_no_calibration": nocal,
        "test_mean_z_square_no_calibration": variants[NOCAL_VARIANT][
            "test_mean_z_square"
        ],
        "validation_mean_z_square": z_summary["validation"]["mean_square"],
        "test_excess_kurtosis": z_summary["test"]["excess_kurtosis"],
        "static_val_c": {
            "c": static["c"],
            "test_nll": static["test_nll"],
            "delta_vs_no_cal": static_delta,
            "hurts": bool(static_delta > HURT_EPSILON),
        },
        "best_regime_matched_c": {
            "variant": best_regime,
            "c": variants[best_regime]["c"],
            "test_nll": regime_nll[best_regime],
            "delta_vs_no_cal": best_regime_delta,
            "beats_static_and_no_cal": bool(
                regime_nll[best_regime] < static["test_nll"] - HURT_EPSILON
                and best_regime_delta < -HURT_EPSILON
            ),
            "selection": "descriptive on test (see selection_note)",
        },
        "conformal": {
            **{
                f"coverage_{level}": conf["levels"][level]["conformal_coverage"]
                for level in ("50", "80", "95")
            },
            **{
                f"coverage_error_{level}": conf["levels"][level][
                    "conformal_coverage_error"
                ]
                for level in ("50", "80", "95")
            },
            "width_ratio_vs_gaussian_95": conf["levels"]["95"][
                "width_ratio_conformal_over_gaussian"
            ],
            "conditional_spread_decile_95": conf[
                "coverage_by_test_time_decile_95"
            ]["spread_max_minus_min"],
        },
        "tails": {
            "validation_t_df": tails["validation_t_fit"]["df"],
            "train_t_df": tails["train_t_fit"]["df"],
            "t_moment_nll_gain": t_gain,
            "t_moment_train_fit_nll_gain": gains["t_moment_train_fit_tails"],
            "t_full_nll_gain": gains["t_full_fitted_tails_and_dispersion"],
            "kde_nll_gain": gains["empirical_kde"],
            "gap_vs_rv6_ols": gap["gap"],
            "tail_share_pct": tail_share,
            "dispersion_share_pct": dispersion_share,
            "dominant_defect": dominant,
        },
        "flags": flags,
    }


def build_verdict(assets: dict[str, Any]) -> dict[str, Any]:
    """Assemble the per arm x asset verdict table plus headline answers."""
    table = {
        asset_key: {
            arm_name: verdict_cell(arm_payload)
            for arm_name, arm_payload in payload["arms"].items()
        }
        for asset_key, payload in assets.items()
    }

    # Headline 1: regime-matched c where static c failed (BTC/ETH raw).
    regime_rescue: dict[str, Any] = {}
    for asset_key in ("btc", "ethusdt"):
        if asset_key not in table:
            continue  # incremental writes may not have every asset yet
        for arm_name in ("raw_f6", "raw_f10", "raw_f10_clipfix"):
            cell = table[asset_key][arm_name]
            regime_rescue[f"{arm_name}/{asset_key}"] = {
                "static_c_delta": cell["static_val_c"]["delta_vs_no_cal"],
                "best_regime_variant": cell["best_regime_matched_c"][
                    "variant"
                ],
                "best_regime_delta": cell["best_regime_matched_c"][
                    "delta_vs_no_cal"
                ],
                "beats_both": cell["best_regime_matched_c"][
                    "beats_static_and_no_cal"
                ],
            }

    # Headline 2: conformal coverage achieved (worst cell per level).
    conformal_headline = {
        level: {
            "max_abs_coverage_error": max(
                abs(cell["conformal"][f"coverage_error_{level}"])
                for asset in table
                for cell in table[asset].values()
            ),
            "error_range": [
                min(
                    cell["conformal"][f"coverage_error_{level}"]
                    for asset in table
                    for cell in table[asset].values()
                ),
                max(
                    cell["conformal"][f"coverage_error_{level}"]
                    for asset in table
                    for cell in table[asset].values()
                ),
            ],
        }
        for level in ("50", "80", "95")
    }

    # Headline 3: the tail cost (share of the residual NLL gap).
    tail_headline = {
        f"{arm_name}/{asset_key}": {
            "gap_vs_rv6_ols": cell["tails"]["gap_vs_rv6_ols"],
            "t_moment_gain": cell["tails"]["t_moment_nll_gain"],
            "tail_share_pct": cell["tails"]["tail_share_pct"],
            "dispersion_share_pct": cell["tails"]["dispersion_share_pct"],
            "dominant": cell["tails"]["dominant_defect"],
        }
        for asset_key in table
        for arm_name, cell in table[asset_key].items()
    }
    return {
        "table": table,
        "q1_regime_matched_c_where_static_failed": regime_rescue,
        "q2_conformal_marginal_coverage": conformal_headline,
        "q3_tail_cost_of_the_nll_gap": tail_headline,
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_documents(assets: dict[str, Any], started: float,
                    provenance_start: dict[str, Any]) -> dict[str, dict]:
    """Assemble the four deliverable documents from the run payload."""
    end_provenance = provenance()
    common_tail = {
        "provenance_at_start": provenance_start,
        "provenance_at_end": end_provenance,
        "provenance_stable_during_run": bool(
            provenance_start["source_sha256"]
            == end_provenance["source_sha256"]
        ),
        "wall_seconds_total": time.perf_counter() - started,
    }
    verdict = build_verdict(assets)
    reproduction = {
        asset_key: payload["reproduction"]
        for asset_key, payload in assets.items()
        if payload["reproduction"]
    }
    verdict_doc = {
        "experiment": "phase11_verdict",
        "question": (
            "per arm x asset: does no-cal / static-c / best regime-c / "
            "conformal / t-tail fix the phase-9 defects, and which defect "
            "(dispersion vs tails) dominates the residual NLL gap?"
        ),
        "arm_wiring": {name: arm["wiring"] for name, arm in ARMS.items()},
        "reproduction": reproduction,
        "reproduction_note": (
            "BTC per-seed references from results/phase8/final_comparison "
            "(raw_f6, residual_rv6), the phase-8 feature grid + "
            "results/phase10/raw_arm_check (raw_f10 arms); tolerance 1e-9; "
            "published 3-seed means: raw f6 0.4356 corr / 1.1951 NLL, "
            "residual-RV6 0.6784 / 0.9999"
        ),
        "reproduction_all_match": bool(
            all(
                entry.get("matches") is not False
                for block in reproduction.values()
                for arm_block in block.values()
                if isinstance(arm_block, dict)
                for entry in arm_block.values()
                if isinstance(entry, dict)
            )
        ),
        **verdict,
        "flags_legend": {
            "static_val_c_HURTS_test_nll": (
                "the phase-9 baseline recalibration increases test NLL"
            ),
            "best_regime_c_HURTS_test_nll": (
                "even the best regime-matched c (descriptive) increases "
                "test NLL"
            ),
            "t_moment_HURTS_test_nll": (
                "the moment-preserving t recalibration increases test NLL"
            ),
            "conformal_coverage_*_off_by_*": (
                "marginal coverage missed nominal by more than 0.05"
            ),
        },
        **common_tail,
    }
    documents = {
        "recalibration.json": {
            "experiment": "phase11_recalibration",
            "question": (
                "does any regime-matched scalar c (validation/train tails, "
                "EWMA) beat BOTH the static whole-validation c and no "
                "calibration where static c failed (BTC/ETH raw)?"
            ),
            "split_discipline": (
                "every c is fit on train-tail or validation z only; test is "
                "scored once, never fitted on"
            ),
            "variants_documented": {
                "none": "c=1 (the model as published)",
                "static_val": "mean(z^2) over the whole validation split",
                "val_tail25/50": "mean(z^2), last 25%/50% of validation",
                "train_tail25/50": "mean(z^2), last 25%/50% of train",
                "train_ewma250/1000": (
                    "terminal EWMA of train z^2 (halflife in anchors)"
                ),
            },
            "assets": project_assets(
                assets, ("z_context", "recalibration")
            ),
            **common_tail,
        },
        "conformal.json": {
            "experiment": "phase11_conformal",
            "question": (
                "do split-conformal central intervals from validation |z| "
                "hit nominal marginal coverage on test, at what width cost "
                "versus the plain Gaussian interval, and (honestly) do they "
                "fix anything beyond marginal coverage?"
            ),
            "split_discipline": "quantiles fit on validation |z| only",
            "subsumption_note": (
                "conformalizing after any scalar c yields the identical "
                "interval, so conformal subsumes static dispersion "
                "correction for coverage"
            ),
            "assets": project_assets(assets, ("conformal",)),
            **common_tail,
        },
        "tails.json": {
            "experiment": "phase11_tails",
            "question": (
                "how much of the residual test-NLL gap versus a correctly "
                "scaled Gaussian reference is tail misspecification versus "
                "dispersion?"
            ),
            "split_discipline": "t/kde fits use validation or train z only",
            "assets": project_assets(
                assets, ("z_context", "tails")
            ),
            **common_tail,
        },
        "verdict.json": verdict_doc,
    }
    return documents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        default="btc,ethusdt,bnbusdt,dogeusdt",
        help="comma-separated asset keys (default: all four)",
    )
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    asset_keys = [key.strip() for key in args.assets.split(",") if key.strip()]
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    provenance_start = provenance()

    assets: dict[str, Any] = {}
    for asset_key in asset_keys:
        assets[asset_key] = run_asset(asset_key)
        # Incremental write so a later-asset crash cannot lose earlier work.
        for name, doc in build_documents(
            assets, started, provenance_start
        ).items():
            path = out_dir / name
            path.write_text(json.dumps(sanitize(doc), indent=1))

    for name, doc in build_documents(
        assets, started, provenance_start
    ).items():
        path = out_dir / name
        path.write_text(json.dumps(sanitize(doc), indent=1))
        print(f"wrote {path}", flush=True)
    print(f"total wall time: {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
