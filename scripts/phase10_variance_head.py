#!/usr/bin/env python3
"""Phase 10: a live variance head for the residual-RV6 recipe (variance skip).

Question
--------
Phase 9 found the flagship residual recipe's uncertainty dishonest: its best
checkpoints are epochs 1-2 (posterior ~ prior), the variance head emits an
essentially constant sigma (sigma_cv 0.08-0.14, Spearman(sigma, |err|) ~ 0),
and its test NLL LOSES to a constant train-variance climatology on 3/4
assets.  The raw arm trains longer and its head works (sigma_cv 0.31-0.53,
beats climatology 4/4), proving the head CAN work -- but the residual recipe
is the point-forecast winner (BTC 0.6784 +/- 0.0105) and we want its mean AND
a live variance.

Fix under test
--------------
A *deterministic variance skip*: the log-variance output coordinate gains a
direct zero-initialized linear read ``w @ s`` of the multi-scale log-RV input
channels (the vol scale), while the mean path, the epistemic propagation, and
the KL are untouched.  ADF moment math (exact, sampling-free): with ``A`` the
log-variance latent and ``s`` a fixed function of the conditioned-on inputs,
``A' = A + w @ s`` gives ``E[A'] = E[A] + w @ s`` and ``Var[A'] = Var[A]`` --
no new variance and no covariance term, so the model starts bitwise at its
current behavior and the NLL gradient alone opens the skip.  A *Bayesian*
skip would additionally add ``s @ diag(Var[w]) @ s`` to Var[A] (exact under
the factorized posterior), but at the near-init posterior that term is
prior-driven (~0.1-0.4 in log-space) and inflates the aleatoric floor before
any training -- the phase-9 design hazard -- so it is deliberately not
enabled.  The ``[hidden; rv]`` variant of the skip is redundant for a
deterministic read: adding ``v @ h`` (the head input's propagated mean) to
the log-variance output is exactly ``W_out[1] += v``, a reparametrization of
the head's own variance row, not a new function; only a Bayesian read there
would add anything, and that is excluded above.

Protocol
--------
Residual-RV6 recipe, exact phase-8 wiring (arm ``residualrv6_f10_clipfix``):
f10 inputs (6 base features + 4 trailing log-RV columns at 61/549/2745/12078
bars, robust-scaled train-only), residualization baseline = 6-column RV-ladder
OLS (61/183/549/1647/2745/12078, train-only fit on normalized train targets,
added back at evaluation), regime clipfix (gradient_clip=150, lr=1e-2),
kl_weight=0.1, kl_warmup_epochs=0, epochs=100, patience=40, min_epochs=10,
batch 256, num_threads=1, seeds 0/1/2.  The skip reads the bar-0 values of
input channels 6..9 (the four RV columns).  4 assets x {skip off, skip on} x
3 seeds; selection by validation NLL exactly as ``train_model`` does it.

Stages (--stages reproduce main raw ablation; artifacts in results/phase10/):
  reproduce  BTC residual-RV6 skip-off, 3 seeds, asserted bitwise against the
             published phase-8 per-seed rows (corr/NLL/CRPS) -- harness proof;
             these runs double as the skip-off BTC arm.
  main       the 4-asset x 2-arm x 3-seed comparison; primary criteria: test
             NLL beats the train-fit constant-variance climatology 4/4 (was
             3/4 losses), sigma_cv >= 0.3, Spearman(sigma, |err|) > 0.1;
             guards: point correlation within 2 seed-sigmas of skip-off,
             calibration (mean z^2, coverage) vs the phase-9 residual row.
  raw        BTC raw arms: raw f6 (no RV channels -> no skip; the phase-9
             coarse-alarm reference) and raw f10 ± skip -- does the skip help
             or hurt a raw-framing arm that has the channels?
  ablation   BTC residual-RV6 skip channel subsets (all four vs target-horizon
             549-bar only vs short 61-bar only), 3 seeds; plus the design
             notes (deterministic-vs-Bayesian, [hidden; rv] redundancy).

Determinism: every ``train_model`` call seeds python/numpy/torch and enables
deterministic algorithms; all features and OLS fits are closed-form NumPy via
the unmodified phase-8 ``DataBank``.  Package change is additive: the skip is
off by default (empty tuple), the default state_dict schema is unchanged, and
the 62-test suite plus the new tests/test_variance_skip.py stay green.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase10_variance_head.py
     [--stages reproduce main raw ablation] [--out results/phase10]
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

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import scripts.phase8_multiscale as phase8  # noqa: E402  (read-only import)
import phase9_uncertainty_audit as phase9  # noqa: E402  (read-only import)

from bayesian_neural.data import prepare_data  # noqa: E402
from bayesian_neural.evaluation import (  # noqa: E402
    PredictionArrays,
    evaluate_predictions,
)
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    predict_split,
    train_model,
)

DEFAULT_OUT = REPO_ROOT / "results" / "phase10"
PHASE8_FINAL = REPO_ROOT / "results" / "phase8" / "final_comparison.json"
PHASE9_SUMMARY = REPO_ROOT / "results" / "phase9" / "summary.json"
BATCH_SIZE = phase8.BATCH_SIZE
SEEDS = phase8.SEEDS
SPLIT_NAMES = ("train", "validation", "test")

# The phase-8 point-forecast winner: residual-RV6, f10 inputs, clipfix regime.
RESIDUAL_ARM = "residual_rv6"
RAW_F6_ARM = "raw_f6"
RAW_F10_ARM = "raw_f10"
ARMS: dict[str, dict[str, Any]] = {
    RESIDUAL_ARM: dict(
        kind="residual", feature_set="f10", regime="clipfix", residual_baseline="rv6"
    ),
    RAW_F6_ARM: dict(kind="raw", feature_set="f6", regime="winner"),
    RAW_F10_ARM: dict(kind="raw", feature_set="f10", regime="winner"),
}
# Skip = bar-0 values of the appended log-RV channels (channels 6..9 for f10).
F10_SKIP_CHANNELS = (6, 7, 8, 9)
ABLATION_CHANNEL_SETS: dict[str, tuple[int, ...]] = {
    "all_four_rv": F10_SKIP_CHANNELS,
    "target_horizon_549_only": (7,),
    "short_scale_61_only": (6,),
}
RV6_LADDER = phase8.FEATURE_SETS["f12"]


# --------------------------------------------------------------------------- #
# Provenance and JSON plumbing
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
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


PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "scripts/phase8_multiscale.py",
    "scripts/phase9_uncertainty_audit.py",
    "scripts/phase10_variance_head.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/training.py",
)


def provenance_snapshot() -> dict[str, str]:
    return {
        relative: (
            sha256(REPO_ROOT / relative)
            if (REPO_ROOT / relative).exists()
            else "MISSING"
        )
        for relative in PROVENANCE_FILES
    }


def environment() -> dict[str, Any]:
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        pass
    return {
        "git_head": commit,
        "git_note": "run is uncommitted work; hashes pin the exact sources",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------- #
# Per-asset data bank (mirrors the phase-8 stage wiring)
# --------------------------------------------------------------------------- #
class AssetRig:
    """Loaded asset + the phase-8 DataBank views the arms need."""

    def __init__(self, asset_key: str, spec: dict[str, Any]) -> None:
        started = time.perf_counter()
        self.key = asset_key
        self.label = spec["label"]
        self.market, self.loader_notes = phase5.load_market(spec)
        self.prepared = prepare_data(self.market, phase8.base_config())
        self.bank = phase8.DataBank(self.market, self.prepared)
        residual_data, rv6_predictions, rv6_coefficients = self.bank.residual_vs(
            "f10", RV6_LADDER
        )
        self.residual_data = residual_data
        self.rv6_predictions = rv6_predictions
        self.rv6_coefficients = rv6_coefficients
        print(
            f"  {self.label}: splits "
            f"{len(self.prepared.train)}/{len(self.prepared.validation)}/"
            f"{len(self.prepared.test)}, rv6 ols coeffs "
            f"{np.round(rv6_coefficients, 4).tolist()} "
            f"(loaded in {time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    def arm_config(self, arm_name: str, seed: int, skip_channels: tuple[int, ...]):
        arm = ARMS[arm_name]
        overrides: dict[str, Any] = dict(phase8.REGIMES[arm["regime"]])
        overrides["input_features"] = len(phase8.FEATURE_SETS[arm["feature_set"]]) + 6
        if skip_channels:
            overrides["variance_skip_channels"] = tuple(skip_channels)
        return phase8.base_config(seed=seed, **overrides)

    def arm_data(self, arm_name: str):
        arm = ARMS[arm_name]
        if arm["kind"] == "raw":
            return self.bank.raw(arm["feature_set"])
        return self.residual_data

    def mapped_prediction_arrays(
        self, result, split_name: str
    ) -> PredictionArrays:
        """Residual-model arrays mapped to original normalized targets.

        Mirrors ``phase2.evaluate_residual_model`` element for element (OLS
        prediction added back, variances rescaled by scale**2, float64
        targets) so the point metrics are bitwise-comparable to phase 8.
        """
        original = getattr(self.prepared, split_name)
        residual_split = getattr(self.residual_data, split_name)
        inputs, _ = _normalized_tensors(residual_split, self.residual_data)
        target = np.asarray(
            self.prepared.normalizer.normalize_targets(original.targets)
        )
        predictions = predict_split(
            result.model,
            inputs,
            torch.from_numpy(target.astype(np.float32)),
            BATCH_SIZE,
            torch.device("cpu"),
        )
        scale = (
            self.residual_data.normalizer.target_scale
            / self.prepared.normalizer.target_scale
        )
        return PredictionArrays(
            location=self.rv6_predictions[split_name] + predictions.location * scale,
            aleatoric_variance=predictions.aleatoric_variance * scale**2,
            epistemic_variance=predictions.epistemic_variance * scale**2,
            total_variance=predictions.total_variance * scale**2,
            target=target,
        )

    def split_arrays(self, result, data, split_name: str) -> PredictionArrays:
        inputs, target = _normalized_tensors(getattr(data, split_name), data)
        return predict_split(
            result.model, inputs, target, BATCH_SIZE, torch.device("cpu")
        )


# --------------------------------------------------------------------------- #
# Per-run driver and metric blocks
# --------------------------------------------------------------------------- #
def run_once(
    rig: AssetRig,
    arm_name: str,
    seed: int,
    skip_channels: tuple[int, ...],
) -> dict[str, Any]:
    label = f"{rig.key}/{arm_name}/seed{seed}/skip={'on' if skip_channels else 'off'}"
    started = time.perf_counter()
    config = rig.arm_config(arm_name, seed, skip_channels)
    data = rig.arm_data(arm_name)
    result = train_model(config, data, close=rig.market.close)
    arm = ARMS[arm_name]
    if arm["kind"] == "residual":
        point_rows = {
            split: phase2.evaluate_residual_model(
                result,
                rig.prepared,
                rig.residual_data,
                rig.rv6_predictions,
                split,
            )
            for split in ("validation", "test")
        }
        arrays = {
            split: rig.mapped_prediction_arrays(result, split) for split in SPLIT_NAMES
        }
        # Internal wiring guard: the array path must reproduce the canonical
        # evaluate_residual_model numbers exactly.
        for split in ("validation", "test"):
            mine = evaluate_predictions(
                arrays[split], rig.prepared.normalizer, config
            ).metrics
            for key in ("correlation", "gaussian_nll_normalized"):
                if not np.isclose(
                    float(mine[key]), point_rows[split][key], rtol=0.0, atol=1e-12
                ):
                    raise AssertionError(
                        f"array wiring guard failed: {label} {split} {key}"
                    )
    else:
        arrays = {
            split: rig.split_arrays(result, data, split) for split in SPLIT_NAMES
        }
        point_rows = {
            split: phase2.metric_view(
                evaluate_predictions(arrays[split], data.normalizer, config)
            )
            for split in ("validation", "test")
        }
    row: dict[str, Any] = {
        "asset": rig.key,
        "arm": arm_name,
        "kind": arm["kind"],
        "seed": int(seed),
        "skip_channels": list(skip_channels),
        "skip_enabled": bool(skip_channels),
        "config": config.to_dict(),
        "best_epoch": int(result.best_epoch),
        "duration_seconds": time.perf_counter() - started,
        "validation_nll_by_epoch": [
            float(entry["validation_nll"]) for entry in result.history
        ],
        "point": point_rows,
        "variance": variance_blocks(arrays, rig.prepared.normalizer.target_scale),
        "model_diagnostics": {
            "variance_skip": result.model.diagnostics()["variance_skip"],
            "variance_skip_weight": [
                float(value)
                for value in (
                    result.model.variance_skip_weight.detach()
                    if skip_channels
                    else []
                )
            ],
        },
    }
    test = row["variance"]["test"]
    print(
        f"  {label}: best_epoch={row['best_epoch']} "
        f"corr={point_rows['test']['correlation']:.4f} "
        f"nll={point_rows['test']['gaussian_nll_normalized']:.4f} "
        f"clim_delta={test['climatology_delta']:+.4f} "
        f"sigma_cv={test['sigma_cv']:.3f} "
        f"spearman={test['spearman']:+.3f} ({row['duration_seconds']:.1f}s)",
        flush=True,
    )
    return row


def variance_blocks(
    arrays: dict[str, PredictionArrays], target_scale: float
) -> dict[str, Any]:
    """Phase-9-style uncertainty metrics on the mapped arrays."""
    train = arrays["train"]
    train_fit = phase9.dispersion_fits(
        train.location, train.total_variance, train.target
    )
    climatology_variance = float(train_fit["mean_square_residual"])
    blocks: dict[str, Any] = {
        "train": {
            "nll_normalized": phase9._nll(
                train.location, train.total_variance, train.target
            ),
            "mean_z_square": float(train_fit["mean_z_square"]),
            "climatology_variance_normalized": climatology_variance,
        }
    }
    for split in ("validation", "test"):
        prediction = arrays[split]
        sigma = np.sqrt(prediction.total_variance)
        z = phase9._z_values(prediction.location, sigma, prediction.target)
        error = prediction.target - prediction.location
        discrimination = phase9.discrimination_block(sigma, np.abs(error))
        nll = phase9._nll(prediction.location, prediction.total_variance, prediction.target)
        climatology_nll = phase9._nll(
            prediction.location,
            np.full(len(prediction.target), climatology_variance),
            prediction.target,
        )
        blocks[split] = {
            "nll_normalized": nll,
            "climatology_nll": climatology_nll,
            "climatology_delta": nll - climatology_nll,
            "climatology_variance_normalized": climatology_variance,
            "mean_z_square": float(np.mean(z * z)),
            "z_std": float(np.std(z)),
            "coverage": phase9.coverage_block(z),
            "mean_sigma_normalized": float(np.mean(sigma)),
            "mean_sigma_target_units": float(np.mean(sigma)) * target_scale,
            "sigma_cv": discrimination["sigma_cv_normalized"],
            "spearman": discrimination["spearman_sigma_abs_error"],
            "decile_contrast": discrimination[
                "decile_contrast_abs_error_last_over_first"
            ],
            "sigma_deciles": discrimination["sigma_deciles"],
            "epistemic_share": float(
                np.mean(prediction.epistemic_variance)
                / np.mean(prediction.total_variance)
            ),
        }
    return blocks


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std over seed rows for every numeric leaf; structure preserved."""

    def walk(items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, dict):
            return {key: walk([item[key] for item in items]) for key in first}
        if (
            isinstance(first, (list, tuple))
            or first is None
            or isinstance(first, (str, bool))
        ):
            return first
        values = np.asarray([float(item) for item in items], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }

    return walk(rows)


# --------------------------------------------------------------------------- #
# Stage: reproduce (bitwise harness proof) -- doubles as the BTC skip-off arm
# --------------------------------------------------------------------------- #
def stage_reproduce() -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]]]:
    published = json.loads(PHASE8_FINAL.read_text())
    expected_rows = published["configs"]["residualrv6_f10_clipfix"]["seeds"]
    rig = AssetRig("btc", phase9.ASSET_SPECS["btc"])
    reproduction: dict[str, Any] = {}
    seed_rows: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        row = run_once(rig, RESIDUAL_ARM, seed, ())
        seed_rows[seed] = row
        expected = expected_rows[str(seed)]["test"]
        observed = row["point"]["test"]
        checks = {}
        for key in ("correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return"):
            difference = abs(observed[key] - expected[key])
            checks[key] = {
                "expected": expected[key],
                "observed": observed[key],
                "abs_diff": difference,
                "matches": bool(difference <= 1e-9),
            }
        reproduction[str(seed)] = checks
        assert all(check["matches"] for check in checks.values()), (
            f"phase-8 reference reproduction failed for seed {seed}: {checks}"
        )
    payload = {
        "experiment": "phase10_reference_reproduction",
        "reference": (
            "results/phase8/final_comparison.json configs."
            "residualrv6_f10_clipfix (BTC, residual-RV6, f10 inputs, clipfix "
            "regime, seeds 0/1/2, mapped test metrics)"
        ),
        "tolerance": 1e-9,
        "per_seed": reproduction,
        "harness_reproduces_phase8_bitwise": True,
    }
    return payload, seed_rows


# --------------------------------------------------------------------------- #
# Stage: main 4-asset comparison
# --------------------------------------------------------------------------- #
def stage_main(
    btc_off_rows: dict[int, dict[str, Any]],
    reproduction: dict[str, Any],
) -> dict[str, Any]:
    runs: dict[str, Any] = {}
    for asset_key, btc_off in (
        ("btc", btc_off_rows),
        ("ethusdt", None),
        ("bnbusdt", None),
        ("dogeusdt", None),
    ):
        started = time.perf_counter()
        rig = AssetRig(asset_key, phase9.ASSET_SPECS[asset_key])
        arm_rows: dict[str, dict[int, dict[str, Any]]] = {
            "skip_off": {},
            "skip_on": {},
        }
        for seed, row in (btc_off or {}).items():
            arm_rows["skip_off"][seed] = row
        for skip_name, channels in (
            ("skip_off", ()) if not btc_off else ("skip_on", F10_SKIP_CHANNELS),
            ("skip_on", F10_SKIP_CHANNELS),
        ):
            for seed in SEEDS:
                if seed in arm_rows[skip_name]:
                    continue
                arm_rows[skip_name][seed] = run_once(rig, RESIDUAL_ARM, seed, channels)
        runs[asset_key] = {RESIDUAL_ARM: arm_rows}
        print(
            f"  {asset_key} arms trained in {time.perf_counter() - started:.1f}s",
            flush=True,
        )

    comparison: dict[str, Any] = {}

    def test_leaf(summary: dict[str, Any], key: str) -> dict[str, float]:
        return summary["variance"]["test"][key]

    verdict_rows: dict[str, dict[str, bool]] = {}
    for asset_key, arms in runs.items():
        block = arms[RESIDUAL_ARM]
        off_rows = [block["skip_off"][seed] for seed in SEEDS]
        on_rows = [block["skip_on"][seed] for seed in SEEDS]
        off_summary = summarize(off_rows)
        on_summary = summarize(on_rows)
        off_corr = off_summary["point"]["test"]["correlation"]
        on_corr = on_summary["point"]["test"]["correlation"]
        off_clim = test_leaf(off_summary, "climatology_delta")
        on_clim = test_leaf(on_summary, "climatology_delta")
        entry: dict[str, Any] = {
            "skip_off": {
                "best_epochs": {row["seed"]: row["best_epoch"] for row in off_rows},
                "point_test": off_summary["point"]["test"],
                "variance_test": off_summary["variance"]["test"],
                "variance_train": off_summary["variance"]["train"],
            },
            "skip_on": {
                "best_epochs": {row["seed"]: row["best_epoch"] for row in on_rows},
                "point_test": on_summary["point"]["test"],
                "variance_test": on_summary["variance"]["test"],
                "variance_train": on_summary["variance"]["train"],
                "skip_weights": {
                    row["seed"]: row["model_diagnostics"]["variance_skip_weight"]
                    for row in on_rows
                },
            },
            "deltas_on_minus_off": {
                "test_correlation": on_corr["mean"] - off_corr["mean"],
                "test_nll": (
                    on_summary["point"]["test"]["gaussian_nll_normalized"]["mean"]
                    - off_summary["point"]["test"]["gaussian_nll_normalized"]["mean"]
                ),
                "climatology_delta": on_clim["mean"] - off_clim["mean"],
                "sigma_cv": (
                    test_leaf(on_summary, "sigma_cv")["mean"]
                    - test_leaf(off_summary, "sigma_cv")["mean"]
                ),
            },
            "verdict": {
                "off_beats_climatology": bool(off_clim["mean"] < 0.0),
                "on_beats_climatology": bool(on_clim["mean"] < 0.0),
                "on_sigma_cv_meets_target": bool(
                    test_leaf(on_summary, "sigma_cv")["mean"] >= 0.3
                ),
                "on_spearman_meets_target": bool(
                    test_leaf(on_summary, "spearman")["mean"] > 0.1
                ),
                "corr_guard_within_2_sigma": bool(
                    on_corr["mean"] >= off_corr["mean"] - 2.0 * off_corr["std"]
                ),
            },
        }
        comparison[asset_key] = entry
        verdict_rows[asset_key] = entry["verdict"]
        print(
            f"  {asset_key}: on clim_delta={on_clim['mean']:+.4f} "
            f"sigma_cv={test_leaf(on_summary, 'sigma_cv')['mean']:.3f} "
            f"spearman={test_leaf(on_summary, 'spearman')['mean']:+.3f} "
            f"corr_guard={entry['verdict']['corr_guard_within_2_sigma']}",
            flush=True,
        )

    climatology_wins = [
        asset
        for asset, verdict in verdict_rows.items()
        if verdict["on_beats_climatology"]
    ]
    payload = {
        "experiment": "phase10_variance_skip_main",
        "question": (
            "Does a deterministic zero-init linear skip from the multi-scale "
            "log-RV input channels into the log-variance output give the "
            "residual-RV6 recipe a live, climatology-beating, discriminative "
            "variance without hurting its point forecast?"
        ),
        "reference_reproduction": reproduction,
        "arm": {
            "name": RESIDUAL_ARM,
            **ARMS[RESIDUAL_ARM],
            "rv6_ladder_horizons": list(RV6_LADDER),
            "skip_channels": list(F10_SKIP_CHANNELS),
            "skip_semantics": (
                "aleatoric log-variance mean += w @ z(rv channels), w zero-init "
                "deterministic; Var[log var], mean path, epistemic, KL untouched"
            ),
        },
        "seeds": list(SEEDS),
        "selection": (
            "train_model validation NLL on the residual target (recipe "
            "semantics unchanged); test metrics mapped to original targets"
        ),
        "runs": runs,
        "comparison": comparison,
        "verdicts": {
            "criteria": {
                "climatology_win": (
                    "mean test climatology_delta < 0 (model beats the constant "
                    "train-variance reference)"
                ),
                "sigma_cv_target": "mean test sigma_cv >= 0.3",
                "spearman_target": "mean test Spearman(sigma, |err|) > 0.1",
                "corr_guard": (
                    "mean test corr(skip on) >= mean corr(off) - 2*std(off)"
                ),
            },
            **verdict_rows,
            "climatology_wins_on": climatology_wins,
            "climatology_win_count_on": f"{len(climatology_wins)}/4",
            "phase9_baseline_climatology_wins": "1/4 (BTC only, HAR-residual arm)",
        },
    }
    return payload


# --------------------------------------------------------------------------- #
# Stage: raw arms (coarse alarm reference and raw f10 ± skip)
# --------------------------------------------------------------------------- #
def stage_raw() -> dict[str, Any]:
    rig = AssetRig("btc", phase9.ASSET_SPECS["btc"])
    arms: dict[str, Any] = {}
    plan = [
        (RAW_F6_ARM, ()),
        (RAW_F10_ARM, ()),
        (RAW_F10_ARM, F10_SKIP_CHANNELS),
    ]
    for arm_name, channels in plan:
        rows = []
        for seed in SEEDS:
            rows.append(run_once(rig, arm_name, seed, channels))
        summary = summarize(rows)
        test = summary["variance"]["test"]
        arms[f"{arm_name}_skip_{'on' if channels else 'off'}"] = {
            "arm": arm_name,
            "skip_channels": list(channels),
            "best_epochs": {row["seed"]: row["best_epoch"] for row in rows},
            "point_test": summary["point"]["test"],
            "variance_test": test,
            "skip_weights": {
                row["seed"]: row["model_diagnostics"]["variance_skip_weight"]
                for row in rows
            },
        }
        print(
            f"  {arm_name} skip={'on' if channels else 'off'}: "
            f"corr={summary['point']['test']['correlation']['mean']:.4f} "
            f"clim_delta={test['climatology_delta']['mean']:+.4f} "
            f"sigma_cv={test['sigma_cv']['mean']:.3f} "
            f"spearman={test['spearman']['mean']:+.3f}",
            flush=True,
        )
    return {
        "experiment": "phase10_raw_arm_check",
        "note": (
            "raw f6 has no RV input channels, so the input-channel skip does "
            "not apply to it -- it is the phase-9 coarse-alarm reference "
            "re-run in this harness.  raw f10 is the raw framing WITH the RV "
            "columns (phase-8 H1: RV-appended raw arms are degraded); the "
            "question is whether the skip helps or hurts there."
        ),
        "arms": arms,
    }


# --------------------------------------------------------------------------- #
# Stage: skip-design ablation
# --------------------------------------------------------------------------- #
DESIGN_NOTES = {
    "deterministic_skip_moments": (
        "A' = A + w@s with w a plain parameter and s a fixed function of the "
        "conditioned-on inputs: E[A'] = E[A] + w@s, Var[A'] = Var[A]. Exact, "
        "no covariance term, zero-init w reproduces the no-skip model bitwise."
    ),
    "bayesian_skip_moments_not_enabled": (
        "With w ~ N(mu_w, diag(s_w^2)) independent of the network weights "
        "under the factorized posterior (s fixed): E[A'] = E[A] + mu_w@s and "
        "Var[A'] = Var[A] + s @ diag(s_w^2) @ s -- a linear term a@x adds "
        "x'Sx to the variance when a is Bayesian.  At the near-init posterior "
        "the residual recipes select (phase 9: posterior std 0.985-0.997x "
        "prior, epistemic share 0.31-0.52), s'Ss is prior-driven "
        "(|z|<=~5-6, prior_std 0.05 -> ~0.1-0.4 in log-space), multiplying "
        "the aleatoric floor by e^0.1..e^0.4 at init -- the phase-9 hazard. "
        "Deliberately not enabled; the deterministic skip is the clean "
        "ablation and stays sampling-free at predict time."
    ),
    "hidden_skip_redundant_for_deterministic_read": (
        "Adding v@h to the log-variance output, where h is the propagated "
        "mean of the head's own input layer, is exactly W_out[variance row] "
        "+= v: the head is already linear in h, so a deterministic hidden "
        "skip reparametrizes an existing weight row (identical function and "
        "gradients) and the [hidden; rv] vs [rv] ablation could only differ "
        "through the Bayesian s'Ss term excluded above.  Not run."
    ),
}


def stage_ablation() -> dict[str, Any]:
    rig = AssetRig("btc", phase9.ASSET_SPECS["btc"])
    variants: dict[str, Any] = {}
    for name, channels in ABLATION_CHANNEL_SETS.items():
        rows = []
        for seed in SEEDS:
            rows.append(run_once(rig, RESIDUAL_ARM, seed, channels))
        summary = summarize(rows)
        test = summary["variance"]["test"]
        variants[name] = {
            "skip_channels": list(channels),
            "best_epochs": {row["seed"]: row["best_epoch"] for row in rows},
            "point_test": summary["point"]["test"],
            "variance_test": test,
            "skip_weights": {
                row["seed"]: row["model_diagnostics"]["variance_skip_weight"]
                for row in rows
            },
        }
        print(
            f"  ablation {name}: clim_delta={test['climatology_delta']['mean']:+.4f} "
            f"sigma_cv={test['sigma_cv']['mean']:.3f} "
            f"spearman={test['spearman']['mean']:+.3f} corr="
            f"{summary['point']['test']['correlation']['mean']:.4f}",
            flush=True,
        )
    return {
        "experiment": "phase10_skip_design_notes_and_channel_ablation",
        "design_notes": DESIGN_NOTES,
        "channel_ablation": variants,
    }


# --------------------------------------------------------------------------- #
# Stage: calibration check vs phase 9
# --------------------------------------------------------------------------- #
def stage_calibration(main_payload: dict[str, Any]) -> dict[str, Any]:
    comparison = main_payload["comparison"]
    phase9_reference: dict[str, Any] = {}
    if PHASE9_SUMMARY.exists():
        summary = json.loads(PHASE9_SUMMARY.read_text())
        for asset_key, table in summary.get("headline_tables", {}).items():
            phase9_reference[asset_key] = {
                arm: {
                    "best_epochs": table[arm].get("best_epochs", {}),
                    "test": {
                        key: table[arm]["test"][key]
                        for key in (
                            "mean_z_square",
                            "coverage_50",
                            "coverage_80",
                            "coverage_95",
                            "spearman_sigma_abs_error",
                            "climatology_delta",
                        )
                        if key in table[arm]["test"]
                    },
                }
                for arm in ("bnn_har_residual", "bnn_raw")
            }
    blocks: dict[str, Any] = {}
    for asset_key, entry in comparison.items():
        def calibration_view(side: dict[str, Any]) -> dict[str, Any]:
            variance = side["variance_test"]
            return {
                "mean_z_square": variance["mean_z_square"],
                "z_std": variance["z_std"],
                "coverage": {
                    level: variance["coverage"][level]["coverage"]
                    for level in ("50", "80", "95")
                },
                "mean_sigma_normalized": variance["mean_sigma_normalized"],
                "nll_normalized": variance["nll_normalized"],
                "climatology_delta": variance["climatology_delta"],
                "spearman": variance["spearman"],
            }

        blocks[asset_key] = {
            "skip_off": calibration_view(entry["skip_off"]),
            "skip_on": calibration_view(entry["skip_on"]),
        }
    return {
        "experiment": "phase10_calibration_check",
        "note": (
            "Test-split calibration (normalized target units, seeds averaged) "
            "for the residual-RV6 arm with the skip off vs on, next to the "
            "phase-9 reference rows for the HAR-residual recipe and the raw "
            "arm (both at their own best epochs)."
        ),
        "phase10": blocks,
        "phase9_reference": phase9_reference,
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=("reproduce", "main", "raw", "ablation"),
        choices=("reproduce", "main", "raw", "ablation"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = time.perf_counter()
    provenance_start = provenance_snapshot()
    environment_block = environment()

    btc_off_rows: dict[int, dict[str, Any]] = {}
    reproduction: dict[str, Any] | None = None
    main_payload: dict[str, Any] | None = None
    if "reproduce" in args.stages:
        started = time.perf_counter()
        reproduction, btc_off_rows = stage_reproduce()
        reproduction["environment"] = environment_block
        reproduction["provenance_at_start"] = provenance_start
        write_json(out_dir / "reference_reproduction.json", reproduction)
        print(f"reproduce done in {time.perf_counter() - started:.1f}s", flush=True)
    if "main" in args.stages:
        started = time.perf_counter()
        if reproduction is None:
            reproduction, btc_off_rows = stage_reproduce()
        main_payload = stage_main(btc_off_rows, reproduction)
        main_payload["environment"] = environment_block
        main_payload["provenance_at_start"] = provenance_start
        main_payload["provenance_at_end"] = provenance_snapshot()
        main_payload["provenance_stable_during_run"] = bool(
            main_payload["provenance_at_start"] == main_payload["provenance_at_end"]
        )
        write_json(out_dir / "final_comparison.json", main_payload)
        print(f"main done in {time.perf_counter() - started:.1f}s", flush=True)
    if "raw" in args.stages:
        started = time.perf_counter()
        raw_payload = stage_raw()
        raw_payload["environment"] = environment_block
        write_json(out_dir / "raw_arm_check.json", raw_payload)
        print(f"raw done in {time.perf_counter() - started:.1f}s", flush=True)
    if "ablation" in args.stages:
        started = time.perf_counter()
        ablation_payload = stage_ablation()
        write_json(out_dir / "skip_ablation.json", ablation_payload)
        print(f"ablation done in {time.perf_counter() - started:.1f}s", flush=True)
    if main_payload is not None:
        calibration = stage_calibration(main_payload)
        calibration["environment"] = environment_block
        write_json(out_dir / "calibration_check.json", calibration)

    print(f"total wall time: {time.perf_counter() - overall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
