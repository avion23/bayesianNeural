#!/usr/bin/env python3
"""Phase 14: how much of the epistemic variance is prior-anchoring (kl_weight)?

Question
--------
The canonical training objective is ``NLL + kl_weight * KL / N`` (training.py),
i.e. the trained "posterior" is q proportional to p(D|w) p(w)^kl_weight.  At
the canonical ``kl_weight=0.1`` the prior is effectively 10x-widened, so the
phase-9 finding (residual-recipe posterior std 0.985-0.997x prior, epistemic
variance pinned near initialization) is exactly what that objective asks for:
the epistemic term may be PRIOR-ANCHORED rather than data-learned.  This phase
quantifies the anchor by re-running the two headline arms at kl_weight=1.0
(the actual Bayesian posterior weight) against the canonical 0.1 and
reporting the deltas -- a measurement, not an adopt decision.

Protocol
--------
Grid (pre-registered): kl_weight in {0.1 (canonical), 1.0} x arms
{raw f10 winner-regime, residual-RV6} x 4 assets x 3 seeds; kl_warmup_epochs=0
and everything else canonical (phase-8/10 wiring: epochs=100, patience=40,
min_epochs=10, batch 256, num_threads=1; residual-RV6 keeps the clipfix
regime and the 6-column RV-ladder residualization).  Every run goes through
the unmodified ``train_model``; residual test metrics are mapped to original
normalized targets (phase-10 array path, bitwise-equal to the canonical one).

Reported per arm/asset (seed mean/std at each kl_weight): epistemic share of
test variance, sigma_cv, mean posterior-std/prior ratio, correlation, NLL,
climatology delta, coverage 50/80/95.  Verdict format (per arm): "at kl=1.0
epistemic share is X (vs Y at 0.1); point corr moves by Z; the
honest-epistemic claim should be stated as ...".  If kl=1.0 keeps correlation
within 2 seed-sigmas on every asset AND improves climatology wins AND improves
mean interval coverage, it is flagged as a RECOMMENDATION CANDIDATE for a
future phase (explicitly not adopted here).

Wiring guards: the kl=0.1 cells must reproduce the published references -- BTC
residual-RV6 per-seed rows bitwise vs results/phase8/final_comparison.json and
BTC raw f10 3-seed mean vs results/phase10/raw_arm_check.json -- proving the
0.1 column IS the canonical recipe.  Script-only: the package (and the
phase-8/9/10/13 harnesses) are only imported, never modified.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase14_kl_sensitivity.py
     [--out results/phase14]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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

import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import scripts.phase10_variance_head as phase10  # noqa: E402  (read-only)
import phase9_uncertainty_audit as phase9  # noqa: E402  (read-only import)
import scripts.phase13_ensemble_posterior as phase13  # noqa: E402  (read-only)

from bayesian_neural.config import override_config  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "phase14"
SPLIT_NAMES = phase13.SPLIT_NAMES
ASSET_KEYS = phase13.ASSET_KEYS
SEEDS = phase13.SEEDS
RESIDUAL_ARM = phase13.RESIDUAL_ARM
RAW_ARM = phase13.RAW_ARM
ARMS = phase13.ARMS
POINT_KEYS = phase13.POINT_KEYS
VARIANCE_KEYS = phase13.VARIANCE_KEYS
COVERAGE_LEVELS = ("50", "80", "95")
KL_WEIGHTS = (0.1, 1.0)  # canonical first; 1.0 = the Bayesian posterior weight
CANONICAL_KL = KL_WEIGHTS[0]
SENSITIVITY_KL = KL_WEIGHTS[1]
CORR_GUARD_SEED_SIGMAS = 2.0

PROVENANCE_FILES = phase13.PROVENANCE_FILES


# --------------------------------------------------------------------------- #
# Provenance and JSON plumbing (phase-10/13 conventions)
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


def provenance_snapshot() -> dict[str, str]:
    return {
        relative: (
            sha256(REPO_ROOT / relative)
            if (REPO_ROOT / relative).exists()
            else "MISSING"
        )
        for relative in PROVENANCE_FILES
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------- #
# Per-run driver: one (arm, asset, seed, kl_weight) cell through train_model
# --------------------------------------------------------------------------- #
def run_cell(rig: phase13.AssetRig, arm_name: str, seed: int, kl_weight: float):
    started = time.perf_counter()
    config = override_config(rig.arm_config(arm_name, seed), kl_weight=kl_weight)
    data = rig.arm_data(arm_name)
    result = train_model(config, data, close=rig.market.close)
    arrays = {
        split: rig.prediction_arrays(result.model, arm_name, split)
        for split in SPLIT_NAMES
    }
    variance = phase10.variance_blocks(arrays, rig.prepared.normalizer.target_scale)
    point = rig.point_rows(result.model, arm_name, config)
    coverage = variance["test"]["coverage"]
    diagnostics = result.model.diagnostics()
    row = {
        "asset": rig.key,
        "arm": arm_name,
        "seed": int(seed),
        "kl_weight": float(kl_weight),
        "config": {
            key: config.to_dict()[key]
            for key in (
                "seed",
                "input_features",
                "gradient_clip",
                "learning_rate",
                "kl_weight",
                "kl_warmup_epochs",
                "epochs",
                "patience",
                "min_epochs",
                "prior_std",
            )
        },
        "best_epoch": int(result.best_epoch),
        "duration_seconds": time.perf_counter() - started,
        "point_test": {key: point["test"][key] for key in POINT_KEYS},
        "validation_nll": float(point["validation"]["gaussian_nll_normalized"]),
        "variance_test": {key: variance["test"][key] for key in VARIANCE_KEYS},
        "coverage_test": {
            level: coverage[level]["coverage"] for level in COVERAGE_LEVELS
        },
        "coverage_abs_error_mean": float(
            np.mean([abs(coverage[level]["error"]) for level in COVERAGE_LEVELS])
        ),
        "posterior_std_prior_ratio": float(
            diagnostics["mean_posterior_std"] / config.prior_std
        ),
        "kl_divergence": float(diagnostics["kl_divergence"]),
    }
    test = row["variance_test"]
    print(
        f"  {rig.key}/{arm_name}/seed{seed} kl={kl_weight}: "
        f"best_epoch={row['best_epoch']} "
        f"corr={row['point_test']['correlation']:.4f} "
        f"nll={test['nll_normalized']:.4f} "
        f"clim={test['climatology_delta']:+.4f} "
        f"sigma_cv={test['sigma_cv']:.3f} "
        f"epi={test['epistemic_share']:.3f} "
        f"ratio={row['posterior_std_prior_ratio']:.3f} "
        f"({row['duration_seconds']:.1f}s)",
        flush=True,
    )
    return row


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


def mean_of_means(
    aggregates: dict[str, dict[str, Any]], path: tuple[str, ...]
) -> float:
    """Average a seed-mean metric over assets (each asset weighted once)."""
    values = []
    for asset in ASSET_KEYS:
        node = aggregates[asset]
        for key in path:
            node = node[key]
        values.append(float(node["mean"]))
    return float(np.mean(values))


# --------------------------------------------------------------------------- #
# Comparison and verdict
# --------------------------------------------------------------------------- #
def honest_epistemic_claim(share_canonical: float, share_one: float) -> str:
    """Sentence for 'the honest-epistemic claim should be stated as ...'."""
    if share_one < 0.5 * share_canonical:
        return (
            "most of the epistemic variance reported at the canonical "
            f"kl_weight=0.1 is prior-anchoring (the widened prior of "
            f"q ~ p(D|w) p(w)^0.1), not data-learned posterior mass: at "
            f"kl_weight=1.0 the epistemic share falls to {share_one:.4f} "
            f"({share_one / share_canonical:.2f}x the 0.1 value), so 0.1-run "
            "epistemic intervals should be described as prior-anchored "
            "regularization, not learned uncertainty"
        )
    if share_one > share_canonical:
        return (
            f"prior-anchoring is NOT the dominant explanation: raising the KL "
            f"weight to 1.0 RAISES the epistemic share from "
            f"{share_canonical:.4f} to {share_one:.4f}, so the canonical "
            "arm's epistemic term behaves like data-driven dispersion "
            "already, and the widened prior mostly scales its magnitude"
        )
    return (
        f"epistemic share is similar at both weights ({share_canonical:.4f} "
        f"at 0.1 vs {share_one:.4f} at 1.0): the canonical arm's epistemic "
        "term is not primarily prior-anchored at this granularity, though "
        "its absolute magnitude may still be inflated by the widened prior"
    )


def arm_comparison(arm_agg: dict[str, Any], arm_name: str) -> dict[str, Any]:
    """kl=1.0 vs kl=0.1 deltas, guards, and the verdict sentence per arm."""

    def kl_block(kl: float) -> dict[str, Any]:
        label = f"kl_{kl}"
        per_asset = {}
        for asset in ASSET_KEYS:
            cell = arm_agg[asset][label]
            per_asset[asset] = {
                "epistemic_share": cell["variance_test"]["epistemic_share"]["mean"],
                "sigma_cv": cell["variance_test"]["sigma_cv"]["mean"],
                "posterior_std_prior_ratio": cell["posterior_std_prior_ratio"]["mean"],
                "correlation": cell["point_test"]["correlation"]["mean"],
                "correlation_std": cell["point_test"]["correlation"]["std"],
                "nll": cell["variance_test"]["nll_normalized"]["mean"],
                "climatology_delta": cell["variance_test"]["climatology_delta"]["mean"],
                "coverage": {
                    level: cell["coverage_test"][level]["mean"]
                    for level in COVERAGE_LEVELS
                },
                "climatology_wins": bool(
                    cell["variance_test"]["climatology_delta"]["mean"] < 0.0
                ),
            }
        return {
            "per_asset": per_asset,
            "epistemic_share_mean_over_assets": mean_of_means(
                arm_agg, (label, "variance_test", "epistemic_share")
            ),
            "sigma_cv_mean_over_assets": mean_of_means(
                arm_agg, (label, "variance_test", "sigma_cv")
            ),
            "posterior_std_prior_ratio_mean_over_assets": mean_of_means(
                arm_agg, (label, "posterior_std_prior_ratio")
            ),
            "correlation_mean_over_assets": mean_of_means(
                arm_agg, (label, "point_test", "correlation")
            ),
            "nll_mean_over_assets": mean_of_means(
                arm_agg, (label, "variance_test", "nll_normalized")
            ),
            "climatology_delta_mean_over_assets": mean_of_means(
                arm_agg, (label, "variance_test", "climatology_delta")
            ),
            "climatology_wins": sum(
                per_asset[asset]["climatology_wins"] for asset in ASSET_KEYS
            ),
            "coverage_abs_error_mean_over_assets": mean_of_means(
                arm_agg, (label, "coverage_abs_error_mean")
            ),
        }

    canonical = kl_block(CANONICAL_KL)
    sensitivity = kl_block(SENSITIVITY_KL)
    guards = {}
    for asset in ASSET_KEYS:
        canonical_corr = arm_agg[asset][f"kl_{CANONICAL_KL}"]["point_test"][
            "correlation"
        ]
        sensitivity_corr = arm_agg[asset][f"kl_{SENSITIVITY_KL}"]["point_test"][
            "correlation"
        ]
        floor = canonical_corr["mean"] - CORR_GUARD_SEED_SIGMAS * canonical_corr["std"]
        guards[asset] = {
            "kl_0p1_mean": canonical_corr["mean"],
            "kl_0p1_std": canonical_corr["std"],
            "kl_1p0_mean": sensitivity_corr["mean"],
            "within_2_seed_sigma_floor": floor,
            "within_2_seed_sigma_pass": bool(sensitivity_corr["mean"] >= floor),
        }
    corr_guard_all = all(
        guards[asset]["within_2_seed_sigma_pass"] for asset in ASSET_KEYS
    )
    climatology_wins_improve = (
        sensitivity["climatology_wins"] > canonical["climatology_wins"]
    )
    coverage_improves = (
        sensitivity["coverage_abs_error_mean_over_assets"]
        < canonical["coverage_abs_error_mean_over_assets"]
    )
    recommendation_candidate = bool(
        corr_guard_all and climatology_wins_improve and coverage_improves
    )
    share_canonical = canonical["epistemic_share_mean_over_assets"]
    share_one = sensitivity["epistemic_share_mean_over_assets"]
    corr_delta = (
        sensitivity["correlation_mean_over_assets"]
        - canonical["correlation_mean_over_assets"]
    )
    verdict_text = (
        f"at kl=1.0 epistemic share is {share_one:.4f} (vs "
        f"{share_canonical:.4f} at 0.1); point corr moves by {corr_delta:+.4f} "
        f"(seed-mean over {len(ASSET_KEYS)} assets); the honest-epistemic "
        f"claim should be stated as: {honest_epistemic_claim(share_canonical, share_one)}"
    )
    return {
        "kl_0p1": canonical,
        "kl_1p0": sensitivity,
        "deltas_one_minus_canonical": {
            "epistemic_share": share_one - share_canonical,
            "point_corr": corr_delta,
            "sigma_cv": (
                sensitivity["sigma_cv_mean_over_assets"]
                - canonical["sigma_cv_mean_over_assets"]
            ),
            "nll": (
                sensitivity["nll_mean_over_assets"] - canonical["nll_mean_over_assets"]
            ),
            "posterior_std_prior_ratio": (
                sensitivity["posterior_std_prior_ratio_mean_over_assets"]
                - canonical["posterior_std_prior_ratio_mean_over_assets"]
            ),
            "climatology_delta": (
                sensitivity["climatology_delta_mean_over_assets"]
                - canonical["climatology_delta_mean_over_assets"]
            ),
        },
        "corr_guards": guards,
        "corr_guard_all_pass": bool(corr_guard_all),
        "climatology_wins_improve": bool(climatology_wins_improve),
        "coverage_improves": bool(coverage_improves),
        "recommendation_candidate_for_future_phase": recommendation_candidate,
        "recommendation_note": (
            "candidate only: phase 14 is a measurement, no adopt decision; a "
            "future phase would need its own pre-registered protocol"
        ),
        "verdict_text": verdict_text,
    }


# --------------------------------------------------------------------------- #
# Reference reproduction (the 0.1 column must BE the canonical recipe)
# --------------------------------------------------------------------------- #
def verify_canonical_column(
    rows: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, Any]:
    published8 = json.loads(phase13.PHASE8_FINAL.read_text())
    published10 = json.loads(phase13.PHASE10_RAW.read_text())
    reproduction: dict[str, Any] = {"tolerance": phase13.BITWISE_TOLERANCE}
    residual_rows = published8["configs"]["residualrv6_f10_clipfix"]["seeds"]
    for seed in SEEDS:
        checks = phase13.check_row(
            rows[RESIDUAL_ARM][seed]["point_test"],
            residual_rows[str(seed)]["test"],
        )
        reproduction[f"{RESIDUAL_ARM}_kl0p1_seed{seed}"] = checks
        assert all(check["matches"] for check in checks.values()), (
            f"kl=0.1 residual-RV6 seed {seed} does not reproduce phase-8: {checks}"
        )
    reference = published10["arms"]["raw_f10_skip_off"]
    observed = {
        key: float(np.mean([rows[RAW_ARM][seed]["point_test"][key] for seed in SEEDS]))
        for key in (
            "correlation",
            "gaussian_nll_normalized",
            "gaussian_crps_raw_return",
        )
    }
    checks = phase13.check_row(observed, reference["point_test"])
    reproduction[f"{RAW_ARM}_kl0p1_3seed_mean"] = checks
    assert all(check["matches"] for check in checks.values()), (
        f"kl=0.1 raw f10 3-seed mean does not reproduce phase-10: {checks}"
    )
    reproduction["canonical_column_is_the_published_recipe"] = True
    return reproduction


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = time.perf_counter()
    provenance_start = provenance_snapshot()

    specs = {
        "btc": phase9.ASSET_SPECS["btc"],
        **{key: phase5.ASSETS[key] for key in ("ethusdt", "bnbusdt", "dogeusdt")},
    }
    rows: dict[str, dict[str, dict[str, dict[int, dict[str, Any]]]]] = {
        arm_name: {asset: {} for asset in ASSET_KEYS} for arm_name in ARMS
    }
    for asset_key in ASSET_KEYS:
        started = time.perf_counter()
        rig = phase13.AssetRig(asset_key, specs[asset_key])
        for arm_name in (RESIDUAL_ARM, RAW_ARM):
            for seed in SEEDS:
                for kl_weight in KL_WEIGHTS:
                    row = run_cell(rig, arm_name, seed, kl_weight)
                    rows[arm_name][asset_key][seed] = rows[arm_name][asset_key].get(
                        seed, {}
                    )
                    rows[arm_name][asset_key][seed][f"kl_{kl_weight}"] = row
        print(
            f"  {asset_key} grid done in {time.perf_counter() - started:.1f}s",
            flush=True,
        )

    reproduction = verify_canonical_column(
        {
            # The published references are BTC-only (phase-8 residual rows,
            # phase-10 raw 3-seed mean): pass the btc column of the grid.
            arm_name: {
                seed: cells[f"kl_{CANONICAL_KL}"]
                for seed, cells in rows[arm_name]["btc"].items()
            }
            for arm_name in (RESIDUAL_ARM, RAW_ARM)
        }
    )

    aggregates: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for arm_name in (RESIDUAL_ARM, RAW_ARM):
        aggregates[arm_name] = {}
        for asset in ASSET_KEYS:
            aggregates[arm_name][asset] = {
                f"kl_{kl}": summarize(
                    [rows[arm_name][asset][seed][f"kl_{kl}"] for seed in SEEDS]
                )
                for kl in KL_WEIGHTS
            }
    comparisons = {
        arm_name: arm_comparison(aggregates[arm_name], arm_name)
        for arm_name in (RESIDUAL_ARM, RAW_ARM)
    }

    payload = {
        "experiment": "phase14_kl_sensitivity",
        "question": (
            "How much of the model's epistemic variance is prior-anchoring? "
            "Re-run the two headline arms at kl_weight=1.0 (the Bayesian "
            "posterior weight) vs the canonical 0.1 (q ~ p(D|w) p(w)^0.1, a "
            "10x-widened prior) and quantify the deltas."
        ),
        "grid": {
            "kl_weights": list(KL_WEIGHTS),
            "arms": {name: ARMS[name] for name in (RESIDUAL_ARM, RAW_ARM)},
            "assets": list(ASSET_KEYS),
            "seeds": list(SEEDS),
            "kl_warmup_epochs": 0,
            "everything_else": "canonical phase-8/10 wiring",
        },
        "decision_status": (
            "quantify only -- no adopt decision; kl=1.0 is evaluated as a "
            "recommendation CANDIDATE for a future phase"
        ),
        "reference_reproduction": reproduction,
        "runs": rows,
        "aggregates": aggregates,
        "comparisons": comparisons,
        "provenance_at_start": provenance_start,
        "provenance_at_end": provenance_snapshot(),
        "provenance_stable_during_run": bool(provenance_start == provenance_snapshot()),
    }
    write_json(out_dir / "kl_sensitivity.json", payload)

    def table_view(arm_name: str) -> dict[str, Any]:
        view: dict[str, Any] = {}
        for asset in ASSET_KEYS:
            view[asset] = {}
            for kl in KL_WEIGHTS:
                cell = aggregates[arm_name][asset][f"kl_{kl}"]
                view[asset][f"kl_{kl}"] = {
                    "epistemic_share": cell["variance_test"]["epistemic_share"],
                    "sigma_cv": cell["variance_test"]["sigma_cv"],
                    "posterior_std_prior_ratio": cell["posterior_std_prior_ratio"],
                    "correlation": cell["point_test"]["correlation"],
                    "nll": cell["variance_test"]["nll_normalized"],
                    "climatology_delta": cell["variance_test"]["climatology_delta"],
                    "coverage": {
                        level: cell["coverage_test"][level] for level in COVERAGE_LEVELS
                    },
                    "best_epoch": cell["best_epoch"],
                }
        return view

    summary = {
        "experiment": "phase14_kl_sensitivity_summary",
        "verdict_texts": {
            arm_name: comparisons[arm_name]["verdict_text"]
            for arm_name in (RESIDUAL_ARM, RAW_ARM)
        },
        "recommendation_candidates": {
            arm_name: {
                "candidate": comparisons[arm_name][
                    "recommendation_candidate_for_future_phase"
                ],
                "corr_guard_all_pass": comparisons[arm_name]["corr_guard_all_pass"],
                "climatology_wins_improve": comparisons[arm_name][
                    "climatology_wins_improve"
                ],
                "coverage_improves": comparisons[arm_name]["coverage_improves"],
            }
            for arm_name in (RESIDUAL_ARM, RAW_ARM)
        },
        "table": {
            arm_name: table_view(arm_name) for arm_name in (RESIDUAL_ARM, RAW_ARM)
        },
        "deltas_one_minus_canonical": {
            arm_name: comparisons[arm_name]["deltas_one_minus_canonical"]
            for arm_name in (RESIDUAL_ARM, RAW_ARM)
        },
        "canonical_column_reproduction": reproduction,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    write_json(out_dir / "summary.json", summary)

    for arm_name, comparison in comparisons.items():
        print(f"  {arm_name}: {comparison['verdict_text']}", flush=True)
        print(
            f"    recommendation candidate: "
            f"{comparison['recommendation_candidate_for_future_phase']} "
            f"(corr_guard={comparison['corr_guard_all_pass']}, "
            f"clim_wins {comparison['kl_0p1']['climatology_wins']} -> "
            f"{comparison['kl_1p0']['climatology_wins']}, "
            f"cov_improves={comparison['coverage_improves']})",
            flush=True,
        )
    print(f"total wall time: {time.perf_counter() - overall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
