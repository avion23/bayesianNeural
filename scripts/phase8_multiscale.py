#!/usr/bin/env python3
"""Phase 8: why the raw vol BNN loses to HAR-RV, and whether multi-scale inputs help.

Question
--------
HAR-RV OLS reaches BTC test correlation 0.615 / NLL 1.073 on the
log-realized-volatility target using three trailing log-RV scalars
(549/2745/12078-bar horizons).  The BNN sees only a 61-bar window, but phase
2 showed the gap is NOT receptive-field information alone: appending exactly
those three scalars to the raw inputs moved test correlation only
0.436 -> 0.439 -- the long-memory information was present and unexploited.
Phase 6 then found ``gradient_clip=1.0`` binds on ~95% of batches and
lifting it (clip=150, lr=1e-2) lifts the raw 6-feature arm to 0.519.  This
phase discriminates four hypotheses:

  H1 optimization -- raw + multi-scale inputs + the clip fix reaches ~0.6
     (the features were fine; the clip was strangling them);
  H2 loss competition -- the heteroskedastic NLL spends capacity on the
     variance head and under-fits the mean; the variance head may itself be
     the better vol model, and mean-only training (fixed predictive
     variance) should then fit the mean better;
  H3 feature normalization -- train-only robust scaling of the long-horizon
     RV features is unstable across the 2018->2025 regime shift (test
     z-scores drift far outside the train range);
  H4 information placement -- per-anchor RV scalars inside a 61-bar window
     still cannot beat a direct linear regression on the same information
     because the BNN wastes capacity re-deriving what OLS gets linearly;
     the residual recipe is the right answer, and the question becomes
     whether residual + multi-scale beats 0.632 (and the linear ceiling).

Protocol
--------
Canonical config unless stated: window 61, horizon 549, strides = horizon,
splits 5007/1080/1080, train-only robust normalization, batch 256,
kl_weight=0.1, kl_warmup_epochs=0, epochs=100, patience=40, min_epochs=10,
num_threads=1 (phase-6 bitwise convention), seed 0 for all grids.

Feature sets (extra columns are per-anchor trailing log-RV over the given
bar horizons, broadcast across every bar of the window, then robust-scaled
train-only like all other inputs; builder =
``bayesian_neural.baseline.multi_scale_log_rv_features``):
  f6      6 base OHLCV-return features (reference);
  f9      + log-RV at {549, 2745, 12078} bars -- exactly HAR's (1x, 5x, 22x)
          columns, the phase-2 arm;
  f10     + log-RV at {61, 549, 2745, 12078} bars (adds the window-length
          short scale);
  f12     + log-RV at {61, 183, 549, 1647, 2745, 12078} bars (adds factor-3
          refinements at h/9, h/3, 3h around HAR's ladder);
  f12win  f12 with RV z-scores winsorized to the train p1/p99 range
          (train-only bounds; H3 probe -- caps test-time extrapolation).

Training regimes:
  winner   gradient_clip=1.0, learning_rate=3e-3 -- the phase-2 winner
           config (the winner kept the repo-default 3e-3 learning rate);
  clipfix  gradient_clip=150.0, learning_rate=1e-2 -- the phase-6 fix.

Stages (--stages grid diagnostics seeds cross_asset; artifacts in
results/phase8/):
  grid         single-seed runs: {f6,f9,f10,f12} x {winner,clipfix} raw,
               f12win x both regimes raw, window-129 x both regimes raw
               (input receptive field widened; HAR refit on its own
               anchors), {f9,f10,f12} x {winner,clipfix} residual, and
               residual-vs-RV6 x {f10,f12} x {winner,clipfix}; plus
               train-only linear probes (HAR's 3 RV columns, and a 6-column
               RV ladder OLS = ``ols_rv6``) and a bitwise wiring guard that
               the generalized residualization reproduces the phase-2
               residual dataset at HAR's horizons.  When the RV-ladder OLS
               outperforms HAR's 3 columns, the residual-vs-RV6 arms swap
               the phase-2 recipe's residualization baseline to it (same
               protocol: train-only OLS fit on normalized train targets,
               added back at evaluation).  Selection by validation NLL
               (raw: canonical val NLL; residual: mapped-to-original-
               targets val NLL, both comparable across arms).  Also
               reproduces the published reference numbers (raw 0.436,
               raw-clipfix 0.519-class seed-0 values, residual recipe,
               HAR 0.615) as a wiring check.
  diagnostics  H2: on raw arms, correlation of the variance-head std and the
               mean head with realized vol, plus a mean-only ablation that
               trains the same network with the predictive variance pinned
               to the unconditional train variance (script-side replica of
               the train loop; only the loss changes).  H3: per-channel
               train/validation/test z-score drift table for the f12 inputs
               plus the target regime shift.
  seeds        3 seeds (0,1,2) for the chosen arms next to the raw f6
               references and the phase-2 residual recipe; verdicts against
               0.632 residual / 0.615 HAR / 0.519 raw-clipfix.
  cross_asset  the grid-best raw and residual arms on ETH/BNB/DOGE (phase-5
               assets loaded through its harness) with per-asset HAR-RV
               references; includes the DOGE naive-arm collapse check under
               the clip fix.

Determinism: every ``train_model`` call seeds python/numpy/torch from
``config.seed`` and enables deterministic algorithms; all features and OLS
fits are closed-form NumPy.  Package changes are additive only
(``multi_scale_log_rv_features``; guarded by
``tests/test_multiscale_features.py``, which also pins bitwise equality with
``har_rv_features`` at HAR's multipliers); every default path is untouched.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase8_multiscale.py
     [--stages grid diagnostics seeds cross_asset] [--out results/phase8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayesian_neural.baseline import (  # noqa: E402
    fit_unconditional_gaussian,
    multi_scale_log_rv_features,
)
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import (  # noqa: E402
    FEATURE_NAMES,
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    prepare_data,
    read_parquet,
)
from bayesian_neural.evaluation import (  # noqa: E402
    PredictionArrays,
    evaluate_predictions,
)
from bayesian_neural.probability import gaussian_nll  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    _ranges,
    build_model,
    kl_weight_for_epoch,
    predict_split,
    train_model,
)
import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)

DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
DEFAULT_OUT = REPO_ROOT / "results" / "phase8"
EXCHANGE = "binance"
SYMBOL = "BTC_USDT"

SEEDS = (0, 1, 2)
SEED = 0
NUM_THREADS = 1
BATCH_SIZE = 256
WINNER = dict(kl_weight=0.1, kl_warmup_epochs=0)
PROTOCOL = dict(epochs=100, patience=40, min_epochs=10)

# Regime label -> RunConfig overrides on top of WINNER+PROTOCOL.  "winner"
# keeps the repo-default learning_rate=3e-3 (the phase-2 winner did not
# override it); "clipfix" is the phase-6 raw-framing fix.
REGIMES: dict[str, dict[str, float]] = {
    "winner": dict(gradient_clip=1.0),
    "clipfix": dict(gradient_clip=150.0, learning_rate=1e-2),
}

HORIZON = 549
# Feature-set label -> trailing log-RV bar horizons appended to the 6 base
# features (channel order = tuple order).  ``f6`` is the bare reference set.
FEATURE_SETS: dict[str, tuple[int, ...]] = {
    "f6": (),
    "f9": (HORIZON, 5 * HORIZON, 22 * HORIZON),
    "f10": (61, HORIZON, 5 * HORIZON, 22 * HORIZON),
    "f12": (61, HORIZON // 3, HORIZON, 3 * HORIZON, 5 * HORIZON, 22 * HORIZON),
    # f12win shares f12's horizons with train-p1/p99 winsorized z-scores.
    "f12win": (61, HORIZON // 3, HORIZON, 3 * HORIZON, 5 * HORIZON, 22 * HORIZON),
}
WINSORIZED = {"f12win"}


def rv_channel_names(spec: str) -> list[str]:
    return [f"log_rv_{h}bars" for h in FEATURE_SETS[spec]]


# Published references (results/phase2/har_seed_comparison.json for the
# per-seed rows, results/phase6/grid.json for the clip-fix seed-0 row).
PUBLISHED = {
    "raw_f6_winner_seed0": {
        "correlation": 0.4220362607495732,
        "gaussian_nll_normalized": 1.1908854364190165,
    },
    "raw_f6_clipfix_seed0": {
        "correlation": 0.5425672237079077,
        "gaussian_nll_normalized": 1.1736520296437758,
    },
    "residual_f9_winner_seed0_mapped": {
        "correlation": 0.6312914022144569,
        "gaussian_nll_normalized": 1.0586812795495766,
    },
    "har_rv_ols": {
        "correlation": 0.6154058103113245,
        "gaussian_nll_normalized": 1.0726548309897763,
    },
}
# 3-seed references quoted from the phase artifacts (BTC).
REFERENCE_MEANS = {
    "raw_f6_winner_3seed": {
        "correlation": 0.4356,
        "gaussian_nll_normalized": 1.1951,
        "gaussian_crps_raw_return": 0.5324,
    },
    "raw_f6_clipfix_3seed": {
        "correlation": 0.5192,
        "gaussian_nll_normalized": 1.1695,
        "gaussian_crps_raw_return": 0.4888,
    },
    "residual_f9_winner_3seed": {
        "correlation": 0.6317,
        "gaussian_nll_normalized": 1.0465,
        "gaussian_crps_raw_return": 0.4322,
    },
    "har_rv_ols": {
        "correlation": 0.6154,
        "gaussian_nll_normalized": 1.0727,
        "gaussian_crps_raw_return": 0.4427,
    },
}

PROVENANCE_FILES = phase5.PROVENANCE_FILES


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuples to plain JSON types."""
    if isinstance(value, np.ndarray):
        return [sanitize(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float):
        return float(value)
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance_snapshot() -> dict[str, str]:
    return {
        relative: (
            sha256(REPO_ROOT / relative)
            if (REPO_ROOT / relative).exists()
            else "MISSING"
        )
        for relative in PROVENANCE_FILES
    }


def base_config(**overrides: object) -> RunConfig:
    values: dict[str, Any] = dict(
        target_mode="log_realized_volatility",
        **WINNER,
        **PROTOCOL,
        num_threads=NUM_THREADS,
        seed=SEED,
    )
    values.update(overrides)
    return RunConfig(**values)


def config_view(config: RunConfig) -> dict[str, Any]:
    keys = (
        "seed",
        "window_size",
        "input_features",
        "hidden_sizes",
        "gradient_clip",
        "learning_rate",
        "kl_weight",
        "kl_warmup_epochs",
    )
    return {key: config.to_dict()[key] for key in keys}


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.corrcoef(left, right)[0, 1])


class DataBank:
    """Cache of augmented raw / residual datasets keyed by feature set."""

    def __init__(self, market: MarketSeries, prepared: PreparedData) -> None:
        self.market = market
        self.prepared = prepared
        self.horizon = base_config().horizon
        self._raw: dict[str, PreparedData] = {"f6": prepared}
        self._augmentation_meta: dict[str, dict] = {}
        self._residual: dict[str, tuple[PreparedData, dict[str, np.ndarray]]] = {}
        self._residual_vs: dict[
            tuple[str, tuple[int, ...]],
            tuple[PreparedData, dict[str, np.ndarray], np.ndarray],
        ] = {}

    def raw(self, spec: str) -> PreparedData:
        if spec not in self._raw:
            self._raw[spec] = self._build_raw(spec)
        return self._raw[spec]

    def augmentation_meta(self, spec: str) -> dict:
        if spec not in self._augmentation_meta:
            self.raw(spec)  # populates the meta (winsorization bounds if any)
        meta = dict(self._augmentation_meta.get(spec, {}))
        meta.setdefault("rv_channel_names", rv_channel_names(spec))
        return meta

    def _build_raw(self, spec: str) -> PreparedData:
        horizons = FEATURE_SETS[spec]
        winsorize = spec in WINSORIZED

        def build(split: ExampleSplit) -> ExampleSplit:
            columns = multi_scale_log_rv_features(
                self.market.close, horizons_bars=horizons, anchors=split.end_bar
            )
            stacked = np.broadcast_to(
                columns[:, None, :],
                (len(split), split.inputs.shape[1], len(horizons)),
            )
            inputs = np.concatenate((split.inputs, stacked.astype(np.float32)), axis=2)
            return ExampleSplit(
                inputs,
                split.targets,
                split.start_bar,
                split.end_bar,
                split.target_end_bar,
                split.end_time_ns,
            )

        train = build(self.prepared.train)
        validation = build(self.prepared.validation)
        test = build(self.prepared.test)
        normalizer = Normalizer.fit(train.inputs, train.targets)
        meta: dict[str, Any] = {"winsorized": winsorize}
        if winsorize:
            # Train-only winsorization bounds: clip each RV column's z-score
            # to the train p1/p99 range, then refit the normalizer on the
            # clipped train inputs.  Applied identically to all splits.
            center = normalizer.feature_center[len(FEATURE_NAMES) :]
            scale = normalizer.feature_scale[len(FEATURE_NAMES) :]
            z_train = (
                np.asarray(train.inputs[:, 0, len(FEATURE_NAMES) :], dtype=np.float64)
                - center
            ) / scale
            lower = np.percentile(z_train, 1.0, axis=0)
            upper = np.percentile(z_train, 99.0, axis=0)

            def clip(split: ExampleSplit) -> ExampleSplit:
                inputs = split.inputs.copy()
                block = inputs[:, :, len(FEATURE_NAMES) :]
                z = (block - center) / scale
                inputs[:, :, len(FEATURE_NAMES) :] = (
                    np.clip(z, lower, upper) * scale + center
                )
                return ExampleSplit(
                    inputs,
                    split.targets,
                    split.start_bar,
                    split.end_bar,
                    split.target_end_bar,
                    split.end_time_ns,
                )

            train, validation, test = (clip(train), clip(validation), clip(test))
            normalizer = Normalizer.fit(train.inputs, train.targets)
            meta["z_lower_bound_p1"] = lower.tolist()
            meta["z_upper_bound_p99"] = upper.tolist()
            meta["clamped_train_fraction"] = [
                float(np.mean((z_train[:, i] < lower[i]) | (z_train[:, i] > upper[i])))
                for i in range(len(horizons))
            ]
        self._augmentation_meta[spec] = meta
        return PreparedData(
            train,
            validation,
            test,
            normalizer,
            self.prepared.expected_interval_ns,
            # Metadata conservation under augmentation.
            gap_dropped_examples=self.prepared.gap_dropped_examples,
        )

    def residual(self, spec: str) -> tuple[PreparedData, dict[str, np.ndarray]]:
        """Residual dataset against the standard 3-column HAR-RV OLS.

        Reuses ``phase2.residual_view`` verbatim: HAR is fitted on the train
        anchors and normalized train targets, residuals are raw-unit, and a
        train-only normalizer is refit on the augmented inputs + residual
        targets.  Generic in the augmented (input-side) dataset.
        """
        if spec not in self._residual:
            _har_model, har_predictions, residual_data = phase2.residual_view(
                self.prepared, self.raw(spec), self.market.close, self.horizon
            )
            self._residual[spec] = (residual_data, har_predictions)
        return self._residual[spec]

    def residual_vs(
        self, spec: str, horizons: tuple[int, ...]
    ) -> tuple[PreparedData, dict[str, np.ndarray], np.ndarray]:
        """Residual dataset against an OLS on intercept + trailing log-RV
        columns at the given bar horizons (train-only fit on normalized
        train targets).

        Same construction as ``phase2.residual_view`` -- which this method
        reproduces bitwise when ``horizons`` is HAR's (h, 5h, 22h) -- so the
        residual baseline can be swapped (HAR's 3 columns vs the 6-column
        RV ladder) without changing anything else about the recipe.  Returns
        the residual PreparedData, per-split OLS predictions in normalized
        units (for the add-back at evaluation), and the OLS coefficients.
        """
        key = (spec, horizons)
        if key not in self._residual_vs:
            close = self.market.close
            prepared = self.prepared

            def design(split: ExampleSplit) -> np.ndarray:
                columns = multi_scale_log_rv_features(
                    close, horizons_bars=horizons, anchors=split.end_bar
                )
                return np.column_stack(
                    (np.ones(len(columns), dtype=np.float64), columns)
                )

            train_target = np.asarray(
                prepared.normalizer.normalize_targets(prepared.train.targets),
                dtype=np.float64,
            )
            coefficients = np.linalg.lstsq(
                design(prepared.train), train_target, rcond=None
            )[0]
            augmented = self.raw(spec)
            predictions: dict[str, np.ndarray] = {}
            splits: dict[str, ExampleSplit] = {}
            for split_name in ("train", "validation", "test"):
                original = getattr(prepared, split_name)
                prediction = design(original) @ coefficients
                predictions[split_name] = prediction
                residuals = (
                    original.targets - prediction * prepared.normalizer.target_scale
                )
                splits[split_name] = ExampleSplit(
                    getattr(augmented, split_name).inputs,
                    residuals.astype(np.float32),
                    original.start_bar,
                    original.end_bar,
                    original.target_end_bar,
                    original.end_time_ns,
                )
            normalizer = Normalizer.fit(splits["train"].inputs, splits["train"].targets)
            self._residual_vs[key] = (
                PreparedData(
                    splits["train"],
                    splits["validation"],
                    splits["test"],
                    normalizer,
                    prepared.expected_interval_ns,
                    # Metadata conservation under augmentation / residualization.
                    gap_dropped_examples=prepared.gap_dropped_examples,
                ),
                predictions,
                coefficients,
            )
        return self._residual_vs[key]


def run_arm(
    name: str,
    kind: str,
    config: RunConfig,
    bank: DataBank,
    spec: str,
    residual_baseline: str = "har3",
) -> dict[str, Any]:
    """Train one arm and return its row with the framing-correct metrics.

    Raw arms score directly.  Residual arms train on residual targets and
    are additionally mapped back to the original normalized targets (the
    residual baseline's prediction added back), which is what makes them
    comparable to raw arms and to HAR-RV OLS.  ``residual_baseline`` selects
    the residualization: ``har3`` is the phase-2 recipe (OLS on the
    549/2745/12078 columns, via ``phase2.residual_view``); ``rv6`` swaps the
    baseline OLS to the 6-column RV ladder (61/183/549/1647/2745/12078,
    train-only, identical protocol).
    """
    started = time.perf_counter()
    if kind == "raw":
        result = train_model(config, bank.raw(spec), close=bank.market.close)
    elif kind == "residual":
        if residual_baseline == "har3":
            residual_data, har_predictions = bank.residual(spec)
        else:
            residual_data, har_predictions, _ = bank.residual_vs(
                spec, FEATURE_SETS["f12"]
            )
        result = train_model(config, residual_data, close=bank.market.close)
    else:
        raise ValueError(f"unknown arm kind {kind!r}")
    row: dict[str, Any] = {
        "kind": kind,
        "feature_set": spec,
        "residual_baseline": residual_baseline if kind == "residual" else None,
        "config": config_view(config),
        "best_epoch": int(result.best_epoch),
        "duration_seconds": time.perf_counter() - started,
        "selection_validation_nll": float(
            result.validation.metrics["gaussian_nll_normalized"]
        ),
        "validation": phase2.metric_view(result.validation),
        "test": phase2.metric_view(result.test),
    }
    if kind == "residual":
        for split in ("validation", "test"):
            mapped = phase2.evaluate_residual_model(
                result, bank.prepared, residual_data, har_predictions, split
            )
            row[f"{split}_mapped_to_original_targets"] = mapped
        row["selection_mapped_validation_nll"] = float(
            row["validation_mapped_to_original_targets"]["gaussian_nll_normalized"]
        )
        row["selection_metric"] = (
            "mapped validation gaussian_nll_normalized (original targets)"
        )
    else:
        row["selection_metric"] = "validation gaussian_nll_normalized"
    return row


def fit_rv_ols(
    close: np.ndarray, horizons: tuple[int, ...], prepared: PreparedData
) -> dict[str, Any]:
    """OLS on intercept + trailing log-RV columns only (linear probe for H4).

    Same construction as HAR-RV OLS but with the extended (or shortened)
    horizon set; evaluated on the identical normalized anchors with a
    constant train-residual variance.
    """

    def design(split: ExampleSplit) -> np.ndarray:
        columns = multi_scale_log_rv_features(
            close, horizons_bars=horizons, anchors=split.end_bar
        )
        return np.column_stack((np.ones(len(columns), dtype=np.float64), columns))

    train_target = np.asarray(
        prepared.normalizer.normalize_targets(prepared.train.targets),
        dtype=np.float64,
    )
    train_design = design(prepared.train)
    coefficients = np.linalg.lstsq(train_design, train_target, rcond=None)[0]
    residual_variance = max(
        float(np.var(train_target - train_design @ coefficients)),
        np.finfo(np.float64).tiny,
    )
    rows: dict[str, dict] = {}
    for split_name in ("validation", "test"):
        split = getattr(prepared, split_name)
        target = np.asarray(
            prepared.normalizer.normalize_targets(split.targets),
            dtype=np.float64,
        )
        count = len(target)
        evaluated = evaluate_predictions(
            PredictionArrays(
                location=design(split) @ coefficients,
                aleatoric_variance=np.full(count, residual_variance),
                epistemic_variance=np.zeros(count),
                total_variance=np.full(count, residual_variance),
                target=target,
            ),
            prepared.normalizer,
            base_config(),
        )
        rows[split_name] = phase2.metric_view(evaluated)
    return {
        "horizons_bars": list(horizons),
        "coefficients": coefficients.tolist(),
        "train_residual_variance_normalized": residual_variance,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Stage: grid
# --------------------------------------------------------------------------- #
def grid_arms() -> list[dict[str, str]]:
    arms = [
        dict(name=f"raw_{spec}_{regime}", kind="raw", feature_set=spec, regime=regime)
        for spec in ("f6", "f9", "f10", "f12")
        for regime in ("winner", "clipfix")
    ]
    arms += [
        dict(
            name=f"raw_f12win_{regime}", kind="raw", feature_set="f12win", regime=regime
        )
        for regime in ("winner", "clipfix")
    ]
    arms += [
        dict(
            name=f"raw129_f12_{regime}", kind="raw129", feature_set="f12", regime=regime
        )
        for regime in ("winner", "clipfix")
    ]
    arms += [
        dict(
            name=f"residual_{spec}_{regime}",
            kind="residual",
            feature_set=spec,
            regime=regime,
            residual_baseline="har3",
        )
        for spec in ("f9", "f10", "f12")
        for regime in ("winner", "clipfix")
    ]
    # The RV6 probe (linear OLS on the 6-column RV ladder) revealed a
    # stronger train-only linear baseline than HAR's 3 columns; these arms
    # keep the phase-2 recipe but swap the residualization baseline to it.
    arms += [
        dict(
            name=f"residualrv6_{spec}_{regime}",
            kind="residual",
            feature_set=spec,
            regime=regime,
            residual_baseline="rv6",
        )
        for spec in ("f10", "f12")
        for regime in ("winner", "clipfix")
    ]
    return arms


def stage_grid(market: MarketSeries, prepared: PreparedData) -> dict[str, Any]:
    bank = DataBank(market, prepared)
    prepared129 = prepare_data(market, base_config(window_size=129))
    bank129 = DataBank(market, prepared129)

    print(
        f"grid: {len(grid_arms())} single-seed runs "
        f"(splits train={len(prepared.train)} validation={len(prepared.validation)} "
        f"test={len(prepared.test)}; window-129 train={len(prepared129.train)})",
        flush=True,
    )
    runs: dict[str, dict] = {}
    for arm in grid_arms():
        overrides: dict[str, Any] = dict(REGIMES[arm["regime"]])
        # f6 has no appended columns, so this equals the 6-feature default.
        overrides["input_features"] = len(FEATURE_SETS[arm["feature_set"]]) + 6
        if arm["kind"] == "raw129":
            overrides["window_size"] = 129
        config = base_config(**overrides)
        active_bank = bank129 if arm["kind"] == "raw129" else bank
        row = run_arm(
            arm["name"],
            "raw" if arm["kind"] == "raw129" else arm["kind"],
            config,
            active_bank,
            arm["feature_set"],
            residual_baseline=arm.get("residual_baseline", "har3"),
        )
        row["arm"] = arm
        runs[arm["name"]] = row
        test_row = row.get("test_mapped_to_original_targets", row["test"])
        print(
            f"  {arm['name']}: best_epoch={row['best_epoch']} "
            f"val_nll={row['selection_validation_nll']:.4f} "
            f"test_corr={test_row['correlation']:.4f} "
            f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
            f"({row['duration_seconds']:.1f}s)",
            flush=True,
        )

    # Deterministic references on the canonical anchors.
    har_model, har_rows = phase2.evaluate_har(market, prepared)
    _har129_model, har129_rows = phase2.evaluate_har(market, prepared129)
    rv6_ols = fit_rv_ols(market.close, FEATURE_SETS["f12"], prepared)
    har3_ols = fit_rv_ols(market.close, FEATURE_SETS["f9"], prepared)
    print(
        "  linear probes: HAR3 test corr "
        f"{har3_ols['rows']['test']['correlation']:.4f}, RV6 test corr "
        f"{rv6_ols['rows']['test']['correlation']:.4f}",
        flush=True,
    )

    # Wiring guard: the generalized residualization (``DataBank.residual_vs``)
    # must reproduce the phase-2 residual dataset bitwise at HAR's horizons.
    _guard_har, guard_preds, guard_resid = phase2.residual_view(
        prepared, bank.raw("f9"), market.close, HORIZON
    )
    guard_resid2, guard_preds2, guard_coef2 = bank.residual_vs("f9", FEATURE_SETS["f9"])
    residual_wiring_guard = {
        "ols_coefficients_bitwise_equal": bool(
            np.array_equal(_guard_har.coefficients, guard_coef2)
        ),
        "ols_predictions_bitwise_equal": all(
            np.array_equal(guard_preds[key], guard_preds2[key]) for key in guard_preds
        ),
        "residual_inputs_bitwise_equal": bool(
            np.array_equal(guard_resid.train.inputs, guard_resid2.train.inputs)
        ),
        "residual_targets_bitwise_equal": bool(
            np.array_equal(guard_resid.train.targets, guard_resid2.train.targets)
        ),
        "target_scale_bitwise_equal": bool(
            guard_resid.normalizer.target_scale == guard_resid2.normalizer.target_scale
        ),
    }
    print(
        "  residual wiring guard (rv6-builder vs phase2 at HAR horizons): "
        f"{residual_wiring_guard}",
        flush=True,
    )

    def select(kind: str, metric: str) -> dict[str, Any]:
        names = [name for name, row in runs.items() if row["arm"]["kind"] == kind]
        winner = min(names, key=lambda name: (runs[name][metric], name))
        ranked = sorted(names, key=lambda name: (runs[name][metric], name))
        return {
            "winner": winner,
            "metric": metric,
            "ranking": ranked,
            "winner_row": runs[winner],
        }

    selections = {
        "best_raw_by_validation_nll": select("raw", "selection_validation_nll"),
        "best_residual_by_mapped_validation_nll": select(
            "residual", "selection_mapped_validation_nll"
        ),
    }
    print(
        f"  selections: raw={selections['best_raw_by_validation_nll']['winner']} "
        f"residual={selections['best_residual_by_mapped_validation_nll']['winner']}",
        flush=True,
    )

    # Reference reproduction check (wiring sanity, seed-0 values).
    reproduction = {}
    for key, row_name, field in (
        ("raw_f6_winner_seed0", "raw_f6_winner", "test"),
        ("raw_f6_clipfix_seed0", "raw_f6_clipfix", "test"),
        (
            "residual_f9_winner_seed0_mapped",
            "residual_f9_winner",
            "test_mapped_to_original_targets",
        ),
    ):
        got = runs[row_name][field]
        expected = PUBLISHED[key]
        reproduction[key] = {
            "expected_correlation": expected["correlation"],
            "observed_correlation": got["correlation"],
            "expected_nll": expected["gaussian_nll_normalized"],
            "observed_nll": got["gaussian_nll_normalized"],
            "matches": bool(
                np.isclose(got["correlation"], expected["correlation"], atol=1e-6)
                and np.isclose(
                    got["gaussian_nll_normalized"],
                    expected["gaussian_nll_normalized"],
                    atol=1e-6,
                )
            ),
        }
    reproduction["har_rv_ols"] = {
        "expected_correlation": PUBLISHED["har_rv_ols"]["correlation"],
        "observed_correlation": har_rows["test"]["correlation"],
        "expected_nll": PUBLISHED["har_rv_ols"]["gaussian_nll_normalized"],
        "observed_nll": har_rows["test"]["gaussian_nll_normalized"],
        "matches": bool(
            np.isclose(
                har_rows["test"]["correlation"],
                PUBLISHED["har_rv_ols"]["correlation"],
                atol=1e-6,
            )
        ),
    }

    return {
        "experiment": "phase8_feature_grid",
        "selection": (
            "raw winner = minimum validation gaussian_nll_normalized over raw "
            "arms (window-61); residual winner = minimum mapped validation "
            "gaussian_nll_normalized over residual arms; window-129 arms are "
            "reported separately (their own anchors and HAR reference); test "
            "metrics are reported for every grid arm for context but the "
            "seeds stage only promotes the validation-selected winners"
        ),
        "protocol": {
            **WINNER,
            **PROTOCOL,
            "num_threads": NUM_THREADS,
            "batch_size": BATCH_SIZE,
            "regimes": {name: dict(value) for name, value in REGIMES.items()},
            "feature_sets": {name: list(value) for name, value in FEATURE_SETS.items()},
        },
        "published_references": PUBLISHED,
        "reference_reproduction": reproduction,
        "runs": runs,
        "selections": selections,
        "linear_probes": {
            "har_rv_ols_3column": {
                "rows": har_rows,
                "coefficients": har_model.coefficients.tolist(),
                "train_residual_variance_normalized": har_model.residual_variance,
            },
            "ols_har3_columns_only": har3_ols,
            "ols_rv6_columns_only": rv6_ols,
        },
        "residual_wiring_guard": residual_wiring_guard,
        "har_rv_ols_window129_reference": har129_rows,
        "window129_split_sizes": {
            "train": len(prepared129.train),
            "validation": len(prepared129.validation),
            "test": len(prepared129.test),
        },
    }


# --------------------------------------------------------------------------- #
# Stage: diagnostics (H2 loss competition + H3 normalization drift)
# --------------------------------------------------------------------------- #
DIAGNOSTIC_ARMS = (
    ("raw_f6_winner", "f6", "winner"),
    ("raw_f6_clipfix", "f6", "clipfix"),
    ("raw_f9_clipfix", "f9", "clipfix"),
    ("raw_f12_clipfix", "f12", "clipfix"),
    ("raw_f12win_clipfix", "f12win", "clipfix"),
)


def _setup_determinism(config: RunConfig) -> tuple[bool, int]:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    if previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)
    return previous_determinism, previous_threads


def _teardown_determinism(previous_determinism: bool, previous_threads: int) -> None:
    if torch.get_num_threads() != previous_threads:
        torch.set_num_threads(previous_threads)
    torch.use_deterministic_algorithms(previous_determinism)


def train_fixed_variance(config: RunConfig, data: PreparedData) -> dict[str, Any]:
    """Mean-only ablation (H2): the canonical train loop with the predictive
    variance pinned to the unconditional train variance.

    Mirrors ``train_model`` exactly (seeding, batching, AdamW, global clip,
    KL term, per-epoch validation, early stopping, best-state selection)
    except that the loss is ``gaussian_nll(mean, fixed_var, target)`` --
    identical gradients to standardized MSE, so the variance head receives
    no gradient and the mean head is trained alone.  Best epoch is selected
    on the same fixed-variance validation NLL (proportional to validation
    MSE), and evaluation uses the same constant variance.
    """
    device = torch.device(config.device)
    previous_determinism, previous_threads = _setup_determinism(config)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(
            data.validation, data
        )
        test_inputs, test_target = _normalized_tensors(data.test, data)
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        fixed_variance = float(
            fit_unconditional_gaussian(train_target.numpy()).variance
        )
        fixed = torch.tensor(fixed_variance)
        history: list[dict[str, float]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        total = len(train_target)
        for epoch in range(1, config.epochs + 1):
            model.train()
            beta = kl_weight_for_epoch(config, epoch)
            total_nll = 0.0
            for start, end in _ranges(total, config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                output = model(train_inputs[start:end])
                batch_target = train_target[start:end]
                batch_nll = gaussian_nll(output.mean, fixed, batch_target)
                kl = model.kl_divergence()
                loss = batch_nll + beta * kl / total
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite objective at epoch {epoch}")
                loss.backward()
                if config.gradient_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        config.gradient_clip,
                        error_if_nonfinite=True,
                    )
                optimizer.step()
                total_nll += (end - start) / total * float(batch_nll.detach())
            with torch.no_grad():
                locations = [
                    model.predict(validation_inputs[start:end].to(device)).mean.cpu()
                    for start, end in _ranges(len(validation_target), config.batch_size)
                ]
                validation_nll = float(
                    gaussian_nll(torch.cat(locations), fixed, validation_target)
                )
            history.append(
                {
                    "epoch": float(epoch),
                    "train_nll": total_nll,
                    "validation_nll": validation_nll,
                }
            )
            if validation_nll < best_metric:
                best_metric = validation_nll
                best_epoch = epoch
                stale = 0
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
            else:
                stale += 1
            if epoch >= config.min_epochs and stale >= config.patience:
                break
        if best_state is None:
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        model.load_state_dict(best_state, strict=True)
        rows: dict[str, dict] = {}
        split_tensors = {
            "validation": (validation_inputs, validation_target),
            "test": (test_inputs, test_target),
        }
        for split_name, (inputs, target) in split_tensors.items():
            predictions = predict_split(
                model, inputs, target, config.batch_size, device
            )
            count = len(target)
            evaluated = evaluate_predictions(
                PredictionArrays(
                    location=predictions.location,
                    aleatoric_variance=np.full(count, fixed_variance),
                    epistemic_variance=np.zeros(count),
                    total_variance=np.full(count, fixed_variance),
                    target=target.detach().cpu().numpy(),
                ),
                data.normalizer,
                config,
            )
            rows[split_name] = phase2.metric_view(evaluated)
            rows[split_name]["mean_target_correlation"] = correlation(
                predictions.location, target.numpy()
            )
        model.cpu()
        return {
            "fixed_variance_normalized": fixed_variance,
            "best_epoch": int(best_epoch),
            "final_train_nll": history[-1]["train_nll"],
            "rows": rows,
        }
    finally:
        _teardown_determinism(previous_determinism, previous_threads)


def head_diagnostics(config: RunConfig, bank: DataBank, spec: str) -> dict[str, Any]:
    """Train the canonical arm and correlate both heads with realized vol."""
    result = train_model(config, bank.raw(spec), close=bank.market.close)
    rows: dict[str, dict] = {}
    data = bank.raw(spec)
    for split_name in ("validation", "test"):
        split = getattr(data, split_name)
        inputs, target = _normalized_tensors(split, data)
        predictions = predict_split(
            result.model, inputs, target, BATCH_SIZE, torch.device("cpu")
        )
        location = predictions.location
        total_std = np.sqrt(predictions.total_variance)
        aleatoric_std = np.sqrt(predictions.aleatoric_variance)
        rows[split_name] = {
            "mean_target_correlation": correlation(location, target.numpy()),
            "total_std_target_correlation": correlation(total_std, target.numpy()),
            "aleatoric_std_target_correlation": correlation(
                aleatoric_std, target.numpy()
            ),
            "mean_total_std": float(total_std.mean()),
        }
    return {
        "config": config_view(result.config),
        "best_epoch": int(result.best_epoch),
        "test_correlation_matches_grid": None,  # filled by the caller
        "rows": rows,
    }


def drift_table(bank: DataBank, spec: str = "f12") -> dict[str, Any]:
    """H3: per-channel train/validation/test z-score drift for the
    augmented inputs (the per-anchor RV columns are constant across a
    window's bars, so bar 0 carries the value; base features are sampled at
    bar 0 as a representative per-example slice)."""
    augmented = bank.raw(spec)
    normalizer = augmented.normalizer
    names = list(FEATURE_NAMES) + rv_channel_names(spec)
    z = {
        split_name: (
            normalizer.normalize_inputs(getattr(augmented, split_name).inputs)
        )[:, 0, :].astype(np.float64)
        for split_name in ("train", "validation", "test")
    }
    train_min = z["train"].min(axis=0)
    train_max = z["train"].max(axis=0)
    quantiles = (1.0, 25.0, 50.0, 75.0, 99.0)
    channels: dict[str, Any] = {}
    for index, name in enumerate(names):
        entry: dict[str, Any] = {}
        for split_name, values in z.items():
            entry[split_name] = {
                f"p{q:g}": float(np.percentile(values[:, index], q)) for q in quantiles
            }
        test_column = z["test"][:, index]
        entry["test_fraction_outside_train_range"] = float(
            np.mean((test_column < train_min[index]) | (test_column > train_max[index]))
        )
        entry["test_fraction_abs_z_above_5"] = float(np.mean(np.abs(test_column) > 5.0))
        channels[name] = entry
    target_stats: dict[str, dict] = {}
    for split_name in ("train", "validation", "test"):
        split = getattr(bank.prepared, split_name)
        raw = np.asarray(split.targets, dtype=np.float64)
        normalized = np.asarray(
            bank.prepared.normalizer.normalize_targets(split.targets),
            dtype=np.float64,
        )
        target_stats[split_name] = {
            "raw_log_rv_mean": float(raw.mean()),
            "raw_log_rv_std": float(raw.std()),
            "normalized_std": float(normalized.std()),
        }
    return {
        "feature_set": spec,
        "normalizer": {
            "target_scale": bank.prepared.normalizer.target_scale,
            "rv_channel_feature_scale": normalizer.feature_scale[
                len(FEATURE_NAMES) :
            ].tolist(),
            "rv_channel_feature_center": normalizer.feature_center[
                len(FEATURE_NAMES) :
            ].tolist(),
        },
        "channels": channels,
        "target_regime": {
            split: dict(values) for split, values in target_stats.items()
        },
    }


def stage_diagnostics(
    market: MarketSeries,
    prepared: PreparedData,
    grid: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    bank = DataBank(market, prepared)
    print(
        f"diagnostics: {len(DIAGNOSTIC_ARMS)} arms, heads + fixed-variance", flush=True
    )
    heads: dict[str, Any] = {}
    fixed_variance: dict[str, Any] = {}
    for name, spec, regime in DIAGNOSTIC_ARMS:
        config = base_config(
            input_features=len(FEATURE_SETS[spec]) + 6, **REGIMES[regime]
        )
        entry = head_diagnostics(config, bank, spec)
        grid_row = grid["runs"][name]
        entry["test_correlation_matches_grid"] = bool(
            np.isclose(
                entry["rows"]["test"]["mean_target_correlation"],
                grid_row["test"]["correlation"],
                atol=1e-9,
            )
        )
        heads[name] = entry
        fixed_variance[name] = train_fixed_variance(config, bank.raw(spec))
        print(
            f"  {name}: mean-corr test "
            f"{heads[name]['rows']['test']['mean_target_correlation']:.4f} -> "
            f"fixed-var {fixed_variance[name]['rows']['test']['mean_target_correlation']:.4f}; "
            f"var-head corr test "
            f"{heads[name]['rows']['test']['total_std_target_correlation']:.4f}",
            flush=True,
        )
    har_test_corr = grid["linear_probes"]["har_rv_ols_3column"]["rows"]["test"][
        "correlation"
    ]
    payload = {
        "experiment": "phase8_diagnostics",
        "hypotheses": {
            "H2_loss_competition": {
                "design": (
                    "for each raw arm: correlate the variance-head std and "
                    "the mean head with the normalized log-RV target, then "
                    "retrain the identical network with the predictive "
                    "variance pinned to the unconditional train variance "
                    "(mean-only ablation; gradients = standardized MSE)"
                ),
                "heads": heads,
                "fixed_variance_ablation": fixed_variance,
                "har_test_correlation_for_reference": har_test_corr,
            },
            "H3_feature_normalization": drift_table(bank, "f12"),
        },
    }
    path = out_dir / "diagnostics.json"
    path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {path}", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Stage: seeds (3 seeds for the chosen arms + references)
# --------------------------------------------------------------------------- #
METRIC_KEYS = ("correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return")


def stage_seeds(
    market: MarketSeries,
    prepared: PreparedData,
    grid: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    bank = DataBank(market, prepared)
    best_raw = grid["selections"]["best_raw_by_validation_nll"]["winner"]
    best_residual = grid["selections"]["best_residual_by_mapped_validation_nll"][
        "winner"
    ]

    def arm_tuple(name: str) -> tuple[str, str, str, str, str]:
        arm = grid["runs"][name]["arm"]
        return (
            name,
            arm["kind"],
            arm["feature_set"],
            arm["regime"],
            arm.get("residual_baseline", "har3"),
        )

    chosen: list[tuple[str, str, str, str, str]] = [
        ("raw_f6_winner", "raw", "f6", "winner", "har3"),
        ("raw_f6_clipfix", "raw", "f6", "clipfix", "har3"),
    ]
    if best_raw not in {entry[0] for entry in chosen}:
        chosen.append(arm_tuple(best_raw))
    chosen.append(("residual_f9_winner", "residual", "f9", "winner", "har3"))
    if best_residual not in {entry[0] for entry in chosen}:
        chosen.append(arm_tuple(best_residual))

    print(f"seeds: {len(chosen)} arms x {SEEDS}", flush=True)
    configs: dict[str, dict] = {}
    for name, kind, spec, regime, baseline in chosen:
        overrides: dict[str, Any] = dict(REGIMES[regime])
        overrides["input_features"] = len(FEATURE_SETS[spec]) + 6
        rows: dict[str, dict] = {}
        durations: dict[str, float] = {}
        for seed in SEEDS:
            row = run_arm(
                name,
                kind,
                base_config(seed=seed, **overrides),
                bank,
                spec,
                residual_baseline=baseline,
            )
            rows[str(seed)] = {
                "validation": row.get(
                    "validation_mapped_to_original_targets",
                    row["validation"],
                ),
                "test": row.get("test_mapped_to_original_targets", row["test"]),
            }
            durations[str(seed)] = row["duration_seconds"]
            test_row = rows[str(seed)]["test"]
            print(
                f"  {name} seed {seed}: test_corr={test_row['correlation']:.4f} "
                f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
                f"test_crps={test_row['gaussian_crps_raw_return']:.4f}",
                flush=True,
            )
        summary: dict[str, dict] = {}
        for split in ("validation", "test"):
            summary[split] = {}
            for metric in METRIC_KEYS:
                values = np.array([rows[str(seed)][split][metric] for seed in SEEDS])
                summary[split][metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                }
        configs[name] = {
            "kind": kind,
            "feature_set": spec,
            "regime": regime,
            "residual_baseline": baseline,
            "seeds": rows,
            "durations_seconds": durations,
            "summary_mean_std": summary,
        }

    har_test = grid["linear_probes"]["har_rv_ols_3column"]["rows"]["test"]
    residual_summary = configs["residual_f9_winner"]["summary_mean_std"]["test"]
    candidates = {
        name: block["summary_mean_std"]["test"] for name, block in configs.items()
    }
    verdicts = {
        "references_3seed_btc": REFERENCE_MEANS,
        "same_run_har_rv_ols_test": {key: har_test[key] for key in METRIC_KEYS},
        "same_run_rv6_ols_test": {
            key: grid["linear_probes"]["ols_rv6_columns_only"]["rows"]["test"][key]
            for key in METRIC_KEYS
        },
        "beats_raw_f6_clipfix_0_519_correlation": {
            name: bool(block["correlation"]["mean"] > 0.5192)
            for name, block in candidates.items()
        },
        "beats_har_0_615_correlation": {
            name: bool(block["correlation"]["mean"] > har_test["correlation"])
            for name, block in candidates.items()
        },
        "beats_residual_0_632_correlation": {
            name: bool(block["correlation"]["mean"] > 0.6317)
            for name, block in candidates.items()
            if name != "residual_f9_winner"
        },
        "beats_residual_0_632_nll": {
            name: bool(
                block["gaussian_nll_normalized"]["mean"]
                < residual_summary["gaussian_nll_normalized"]["mean"]
            )
            for name, block in candidates.items()
            if name != "residual_f9_winner"
        },
    }
    payload = {
        "experiment": "phase8_final_comparison",
        "seeds": list(SEEDS),
        "selection": (
            "arms promoted from the validation-selected grid winners, re-run "
            "with 3 seeds next to the raw f6 references and the phase-2 "
            "residual recipe; residual metrics mapped to original targets"
        ),
        "chosen_arms": [
            {
                "name": name,
                "kind": kind,
                "feature_set": spec,
                "regime": regime,
                "residual_baseline": baseline,
            }
            for name, kind, spec, regime, baseline in chosen
        ],
        "configs": configs,
        "verdicts": verdicts,
    }
    path = out_dir / "final_comparison.json"
    path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {path}", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Stage: cross-asset replication
# --------------------------------------------------------------------------- #
def stage_cross_asset(grid: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    best_raw = grid["selections"]["best_raw_by_validation_nll"]["winner"]
    best_residual = grid["selections"]["best_residual_by_mapped_validation_nll"][
        "winner"
    ]
    best_raw_arm = grid["runs"][best_raw]["arm"]
    best_residual_arm = grid["runs"][best_residual]["arm"]

    def arm_spec(
        kind: str,
        name: str,
        feature_set: str,
        regime: str,
        baseline: str = "har3",
    ):
        overrides: dict[str, Any] = dict(REGIMES[regime])
        overrides["input_features"] = len(FEATURE_SETS[feature_set]) + 6
        return name, kind, feature_set, regime, baseline, overrides

    cross_arms = [
        arm_spec("raw", "raw_f6_clipfix", "f6", "clipfix"),
        arm_spec("raw", best_raw, best_raw_arm["feature_set"], best_raw_arm["regime"]),
        arm_spec("residual", "residual_f9_winner", "f9", "winner", "har3"),
        arm_spec(
            "residual",
            best_residual,
            best_residual_arm["feature_set"],
            best_residual_arm["regime"],
            best_residual_arm.get("residual_baseline", "har3"),
        ),
    ]
    # Deduplicate by name while keeping order.
    seen: set[str] = set()
    unique_arms = []
    for arm in cross_arms:
        if arm[0] in seen:
            continue
        seen.add(arm[0])
        unique_arms.append(arm)

    assets: dict[str, Any] = {}
    for asset_key in ("ethusdt", "bnbusdt", "dogeusdt"):
        spec_asset = phase5.ASSETS[asset_key]
        started = time.perf_counter()
        market, loader_notes = phase5.load_market(spec_asset)
        prepared = prepare_data(market, base_config())
        bank = DataBank(market, prepared)
        har_model, har_rows = phase2.evaluate_har(market, prepared)
        print(
            f"cross_asset {asset_key}: {len(prepared.train)}/"
            f"{len(prepared.validation)}/{len(prepared.test)} splits, "
            f"HAR test corr {har_rows['test']['correlation']:.4f} "
            f"(loaded in {time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        arms: dict[str, dict] = {
            "har_rv_ols": {
                "rows": har_rows,
                "coefficients": har_model.coefficients.tolist(),
            }
        }
        for (
            name,
            kind,
            feature_set,
            regime,
            baseline,
            overrides,
        ) in unique_arms:
            rows: dict[str, dict] = {}
            for seed in SEEDS:
                row = run_arm(
                    name,
                    kind,
                    base_config(seed=seed, **overrides),
                    bank,
                    feature_set,
                    residual_baseline=baseline,
                )
                rows[str(seed)] = {
                    "validation": row.get(
                        "validation_mapped_to_original_targets",
                        row["validation"],
                    ),
                    "test": row.get("test_mapped_to_original_targets", row["test"]),
                }
            summary: dict[str, dict] = {}
            for split in ("validation", "test"):
                summary[split] = {}
                for metric in METRIC_KEYS:
                    values = np.array(
                        [rows[str(seed)][split][metric] for seed in SEEDS]
                    )
                    summary[split][metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)),
                    }
            arms[name] = {
                "kind": kind,
                "feature_set": feature_set,
                "regime": regime,
                "residual_baseline": baseline,
                "summary_mean_std": summary,
            }
            test_row = summary["test"]
            print(
                f"  {name}: test_corr={test_row['correlation']['mean']:.4f}"
                f"+-{test_row['correlation']['std']:.4f} "
                f"test_nll={test_row['gaussian_nll_normalized']['mean']:.4f}",
                flush=True,
            )
        # Per-asset RV6 linear probe: does the "6-column RV ladder is the
        # stronger linear baseline" finding replicate off BTC?
        rv6_ols = fit_rv_ols(market.close, FEATURE_SETS["f12"], prepared)
        arms["rv6_ols_6column"] = {
            "kind": "linear_probe",
            "rows": rv6_ols["rows"],
            "coefficients": rv6_ols["coefficients"],
            "train_residual_variance_normalized": rv6_ols[
                "train_residual_variance_normalized"
            ],
        }
        print(
            f"  rv6_ols_6column: test_corr={rv6_ols['rows']['test']['correlation']:.4f}",
            flush=True,
        )
        assets[asset_key] = {
            "label": spec_asset["label"],
            "source": str(spec_asset["path"].relative_to(REPO_ROOT)),
            "loader_notes": loader_notes,
            "har_rv_ols_test_correlation": har_rows["test"]["correlation"],
            "arms": arms,
        }

    # Verdict table: does the BTC finding replicate?
    verdict: dict[str, Any] = {}
    for asset_key, block in assets.items():
        arms = block["arms"]
        har = arms["har_rv_ols"]["rows"]["test"]["correlation"]
        rv6 = arms["rv6_ols_6column"]["rows"]["test"]["correlation"]
        entry: dict[str, Any] = {
            "har_test_correlation": har,
            "rv6_ols_test_correlation": rv6,
            "rv6_minus_har": rv6 - har,
        }
        for name, arm in arms.items():
            if name in ("har_rv_ols", "rv6_ols_6column"):
                continue
            stats = arm["summary_mean_std"]["test"]
            entry[f"{name}_test_corr"] = stats["correlation"]["mean"]
            entry[f"{name}_test_corr_minus_har"] = stats["correlation"]["mean"] - har
            entry[f"{name}_test_corr_minus_rv6"] = stats["correlation"]["mean"] - rv6
        verdict[asset_key] = entry

    return {
        "experiment": "phase8_cross_asset",
        "seeds": list(SEEDS),
        "arms": [
            {
                "name": name,
                "kind": kind,
                "feature_set": feature_set,
                "regime": regime,
                "residual_baseline": baseline,
            }
            for name, kind, feature_set, regime, baseline, _ in unique_arms
        ],
        "assets": assets,
        "verdict": verdict,
        "phase5_note": (
            "phase-5 found the plain 9-feature raw arm collapses on DOGE "
            "(corr 0.18 +- 0.06); the raw multiscale + clipfix arm here is "
            "the corresponding naive-arm check under the phase-6 clip fix"
        ),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=("grid", "diagnostics", "seeds", "cross_asset"),
        choices=("grid", "diagnostics", "seeds", "cross_asset"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_started = time.perf_counter()
    provenance_at_start = provenance_snapshot()
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }

    market = prepared = None
    grid: dict[str, Any] | None = None
    if "grid" in args.stages:
        market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
        prepared = prepare_data(market, base_config())
        started = time.perf_counter()
        grid = stage_grid(market, prepared)
        grid["environment"] = environment
        grid["provenance_at_start"] = provenance_at_start
        path = out_dir / "feature_grid.json"
        path.write_text(json.dumps(sanitize(grid), indent=1))
        print(
            f"grid stage done in {time.perf_counter() - started:.1f}s; wrote {path}",
            flush=True,
        )
    else:
        grid = json.loads((out_dir / "feature_grid.json").read_text())

    if "diagnostics" in args.stages:
        if market is None:
            market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
            prepared = prepare_data(market, base_config())
        stage_diagnostics(market, prepared, grid, out_dir)

    if "seeds" in args.stages:
        if market is None:
            market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
            prepared = prepare_data(market, base_config())
        stage_seeds(market, prepared, grid, out_dir)

    if "cross_asset" in args.stages:
        started = time.perf_counter()
        cross = stage_cross_asset(grid, out_dir)
        cross["environment"] = environment
        cross["provenance_at_start"] = provenance_at_start
        cross["provenance_at_end"] = provenance_snapshot()
        cross["provenance_stable_during_run"] = bool(
            cross["provenance_at_start"] == cross["provenance_at_end"]
        )
        path = out_dir / "cross_asset.json"
        path.write_text(json.dumps(sanitize(cross), indent=1))
        print(
            f"cross_asset stage done in {time.perf_counter() - started:.1f}s; "
            f"wrote {path}",
            flush=True,
        )

    print(
        f"total wall time: {time.perf_counter() - overall_started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
