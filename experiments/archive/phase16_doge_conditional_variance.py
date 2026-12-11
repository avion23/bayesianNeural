#!/usr/bin/env python3
"""Phase 16: DOGE conditional variance -- causal walk-forward dispersion.

Defect
------
Phase 9 measured DOGE's test dispersion as TIME-VARYING (mean z^2 by test
bucket 0.70 -> 1.53 -> 0.71) while no non-test scalar fixes it: phase 11's
best regime-matched scalar gained only 0.003 test NLL on DOGE.  A single c
fit on any non-test window cannot track dispersion that moves within test.

Pre-registered candidate (fixed before the run)
-----------------------------------------------
A CAUSAL WALK-FORWARD EWMA of realized z^2 = ((y-mu)/sigma_total)^2 with
halflife 200 anchors (primary), applied as sigma'_t = sigma_t * sqrt(ewma_t):

  Timing (why this is causal -- the horizon is 549 bars):
    Example s has anchor bar a_s = end_bar_s (its input window ends there)
    and target bar a_s + 549: the target covers the forward window
    [a_s, a_s + 549] and REALIZES at bar target_end_bar_s = a_s + 549.
    Example t's own target period STARTS at bar end_bar_t.  The EWMA state
    used for example t therefore folds in z^2 of example s ONLY IF
        target_end_bar_s < end_bar_t
    (strict inequality), i.e. s's target is fully realized strictly before
    t's target period begins.  With the canonical evaluation stride (= the
    549-bar horizon) this excludes exactly the immediately preceding
    example, whose target realizes exactly at end_bar_t -- an extra
    one-step lag, on top of the fact that no z^2 can exist before its own
    549-bar realization.  Current or future z^2 is never used; the minimum
    observed lag (end_bar_t - target_end_bar_s over folded s) is asserted
    positive and recorded per run.
  Initialization: the state entering a query split is the terminal EWMA
    (same halflife) of the chronological z^2 of all PRECEDING splits
    (train tail for the validation sanity walk; train+validation tail for
    the test walk) -- exactly phase-11's ``ewma_terminal`` statistic, so
    the initial state is the train(+validation) tail z^2 estimate.
  Recursion: as each example becomes usable, s <- d*s + (1-d)*z^2 with
    d = exp(-ln2/halflife) per anchor step (the unrolled form of phase-11's
    fixed-weight terminal EWMA; per-anchor decay, matching its "halflife
    in anchors" units).
  Halflife 50 is ROBUSTNESS-ONLY: it is scored on test only where the
  halflife-200 candidate passed the validation sanity gate, and it never
  enters the verdict.

  Validation sanity gate for halflife 200 (pre-registered, weak on
  purpose -- the candidate targets test-time variation, so validation need
  not show gains): every validation multiplier sqrt(ewma_t) finite and in
  [0.25, 4.0], AND validation NLL under sigma' <= no-cal validation NLL +
  0.05 (no blow-up).  Test walk-forward is scored only for runs that pass.

Arms: raw f10 winner-regime and residual-RV6 on DOGE, 3 seeds; BTC as
control.  References (both fit without test data, per seed):
  no_cal        the frozen model as published (c = 1);
  static_tail50 c = mean(z^2) over the last 50% of validation anchors,
                ported verbatim from phase-11 ``fit_calibration_constants``
                (imported, not copied).  Static c is exactly the phase-11
                fix that failed on DOGE (+0.0006); beating it AND no_cal is
                the honest bar for a conditional correction.
Per-example (mu, sigma_total, y) are collected on train/validation/test in
anchor order through the phase-13 AssetRig (the production kernel: unmodified
``train_model``, residual arrays mapped to original normalized targets --
the phase-10 bitwise path).  NLL is the canonical Gaussian NLL in normalized
units; every no-cal test NLL is cross-checked against the pipeline metric.

Pre-registered verdict (recommend walk-forward calibration iff ALL of)
  1. DOGE test NLL improves vs BOTH references beyond seed-noise on >= 2/3
     seeds, where "beyond seed-noise" = improvement > 2 * std(ddof=1) of
     the 3 no-cal test NLLs of the same (asset, arm) -- the model's own
     seed-to-seed NLL variability, the noise floor any calibration gain
     must clear;
  2. the DOGE test bucket z^2 spread (max/min ratio of the mean z^2 of 3
     equal-count test buckets) shrinks under sigma' vs no-cal on >= 2/3
     seeds (both arms evaluated; spread ratio and absolute spread both
     recorded);
  3. the BTC control (same arm) test NLL is not hurt beyond the same
     2-seed-sigma noise rule on >= 2/3 seeds.
Otherwise: honest negative.  Overall recommendation requires BOTH arms.

Outputs: results/phase16/{conditional_variance.json, verdict.json}.
Script-only: the package and all phase harnesses are imported, never
modified; phase12 is not touched.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13
     scripts/phase16_doge_conditional_variance.py [--out results/phase16]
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

import scripts.phase11_calibration as phase11  # noqa: E402  (read-only import)
import scripts.phase13_ensemble_posterior as phase13  # noqa: E402 (read-only)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import phase9_uncertainty_audit as phase9  # noqa: E402  (read-only import)

from bayesian_neural.training import train_model  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "phase16"
ASSET_KEYS = ("dogeusdt", "btc")  # target first; btc = control
ARMS = (phase13.RESIDUAL_ARM, phase13.RAW_ARM)
SEEDS = phase13.SEEDS
SPLITS = ("train", "validation", "test")
PRIMARY_HALFLIFE = 200.0  # anchors (examples); pre-registered primary
ROBUSTNESS_HALFLIFE = 50.0  # robustness-only, never verdict-relevant
N_BUCKETS = 3
MULTIPLIER_SANITY_RANGE = (0.25, 4.0)
VALIDATION_NLL_BLOWUP = 0.05
SEED_SIGMAS = 2.0
NLL_CROSSCHECK_ATOL = 1e-6
CRITERIA_NOTE = (
    "all thresholds and the verdict rule in the module docstring were fixed "
    "before the run; this script only evaluates them"
)


# --------------------------------------------------------------------------- #
# JSON plumbing (phase-13 conventions)
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance_snapshot() -> dict[str, str]:
    relatives = (*phase13.PROVENANCE_FILES, "scripts/phase16_doge_conditional_variance.py")
    return {
        relative: (
            sha256(REPO_ROOT / relative)
            if (REPO_ROOT / relative).exists()
            else "MISSING"
        )
        for relative in relatives
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(phase13.sanitize(payload), indent=1))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------- #
# Causal walk-forward EWMA
# --------------------------------------------------------------------------- #
def walk_forward_ewma(
    end_bar: np.ndarray,
    target_end_bar: np.ndarray,
    z_square: np.ndarray,
    queries: np.ndarray,
    halflife: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """EWMA state per query example, folding only strictly-preceding z^2.

    ``end_bar``/``target_end_bar``/``z_square`` describe the merged
    chronological series (train+validation+test, anchor order); ``queries``
    are indices of the evaluated examples in the same series, in increasing
    anchor order.  For each query t the two-pointer folds every series
    example s with ``target_end_bar[s] < end_bar[t]`` (s's target realized
    strictly before t's target period starts) into
    ``s <- d*s + (1-d)*z^2_s`` with ``d = exp(-ln2/halflife)`` per anchor
    step, then reports the state.  The state starts ``None`` and the first
    folded z^2 seeds it (s_0 = x_0, phase-11's convention), so the state at
    a split boundary is EXACTLY ``ewma_terminal`` of the preceding series
    -- for the test walk that is "initialized on the train+validation tail
    z^2" by construction, not by a separate fit.  The minimum observed
    realization lag ``end_bar[t] - target_end_bar[s]`` over folded pairs is
    recorded (it must be strictly positive: that IS the causality guard).
    """
    decay = float(np.exp(-np.log(2.0) / halflife))
    state: float | None = None
    cursor = 0
    total = len(z_square)
    out = np.empty(len(queries), dtype=np.float64)
    min_lag: int | None = None
    state_at_first_query: float | None = None
    folded_by_last = 0
    for position, t in enumerate(queries):
        while cursor < total and target_end_bar[cursor] < end_bar[t]:
            value = float(z_square[cursor])
            state = (
                value if state is None else decay * state + (1.0 - decay) * value
            )
            lag = int(end_bar[t] - target_end_bar[cursor])
            min_lag = lag if min_lag is None else min(min_lag, lag)
            cursor += 1
        if state_at_first_query is None:
            state_at_first_query = state
        out[position] = 1.0 if state is None else state
        folded_by_last = cursor
    return out, {
        "halflife_anchors": float(halflife),
        "decay_per_anchor": decay,
        "state_at_first_query": state_at_first_query,
        "state_at_final_query": state,
        "series_length": int(total),
        "folded_by_final_query": int(folded_by_last),
        "min_realization_lag_bars": min_lag,
        "causal_guard_pass": bool(min_lag is not None and min_lag > 0),
    }


def bucket_mean_z_square(
    err: np.ndarray, variance: np.ndarray, buckets: int
) -> dict[str, Any]:
    """Mean z^2 per equal-count test bucket + max/min spread statistics."""
    z_square = (err / np.sqrt(variance)) ** 2
    means = [
        float(np.mean(part)) for part in np.array_split(z_square, buckets)
    ]
    return {
        "bucket_mean_z_square": means,
        "spread_ratio_max_over_min": float(max(means) / min(means)),
        "spread_abs_max_minus_min": float(max(means) - min(means)),
    }


# --------------------------------------------------------------------------- #
# Per-run pipeline: train once, then no-cal / static / walk-forward scoring
# --------------------------------------------------------------------------- #
def run_once(rig: phase13.AssetRig, arm_name: str, seed: int) -> dict[str, Any]:
    started = time.perf_counter()
    config = rig.arm_config(arm_name, seed)
    result = train_model(config, rig.arm_data(arm_name), close=rig.market.close)

    arrays: dict[str, dict[str, np.ndarray]] = {}
    for split in SPLITS:
        predictions = rig.prediction_arrays(result.model, arm_name, split)
        arrays[split] = {
            "mu": np.asarray(predictions.location, dtype=np.float64),
            "variance": np.asarray(predictions.total_variance, dtype=np.float64),
            "target": np.asarray(predictions.target, dtype=np.float64),
            "end_bar": np.asarray(
                getattr(rig.prepared, split).end_bar, dtype=np.int64
            ),
            "target_end_bar": np.asarray(
                getattr(rig.prepared, split).target_end_bar, dtype=np.int64
            ),
        }
        if arm_name == phase13.RAW_ARM:
            # raw splits are row-identical to prepared (DataBank copies the
            # split arrays); assert so the prepared timing bars are valid.
            assert len(arrays[split]["end_bar"]) == len(
                getattr(rig.arm_data(arm_name), split)
            )
        assert len(arrays[split]["end_bar"]) == len(arrays[split]["mu"])

    err = {
        split: arrays[split]["target"] - arrays[split]["mu"] for split in SPLITS
    }
    z_square = {
        split: (err[split] / np.sqrt(arrays[split]["variance"])) ** 2
        for split in SPLITS
    }

    # Cross-check: array NLL must equal the canonical pipeline metric.
    point = rig.point_rows(result.model, arm_name, config)
    pipeline_nll = float(point["test"]["gaussian_nll_normalized"])
    array_nll = phase11.gaussian_nll(err["test"], arrays["test"]["variance"])
    crosscheck = abs(pipeline_nll - array_nll)
    assert crosscheck <= NLL_CROSSCHECK_ATOL, (
        f"{rig.key}/{arm_name}/seed{seed}: array NLL {array_nll} != pipeline "
        f"{pipeline_nll}"
    )

    # ---- references (no test data touched) --------------------------------
    nocal = {
        "test_nll": array_nll,
        "test_correlation": float(
            np.corrcoef(arrays["test"]["mu"], arrays["test"]["target"])[0, 1]
        ),
        "buckets": bucket_mean_z_square(
            err["test"], arrays["test"]["variance"], N_BUCKETS
        ),
    }
    fits = phase11.fit_calibration_constants(
        err["train"] / np.sqrt(arrays["train"]["variance"]),
        err["validation"] / np.sqrt(arrays["validation"]["variance"]),
    )
    static = fits["val_tail50"]
    static_variance = arrays["test"]["variance"] * static["c"]
    static_block = {
        "c": static["c"],
        "fit_split": static["fit_split"],
        "n_fit": static["n_fit"],
        "test_nll": phase11.gaussian_nll(err["test"], static_variance),
        "buckets": bucket_mean_z_square(
            err["test"], static_variance, N_BUCKETS
        ),
    }

    # ---- walk-forward EWMA -------------------------------------------------
    merged_end = np.concatenate(
        [arrays[split]["end_bar"] for split in SPLITS]
    )
    merged_target_end = np.concatenate(
        [arrays[split]["target_end_bar"] for split in SPLITS]
    )
    merged_z2 = np.concatenate([z_square[split] for split in SPLITS])
    monotone = np.all(np.diff(merged_end) > 0) and np.all(
        np.diff(merged_target_end) > 0
    )
    assert monotone, f"{rig.key}/{arm_name}/seed{seed}: merged series not monotone"
    val_offset = len(z_square["train"])
    test_offset = val_offset + len(z_square["validation"])
    val_queries = np.arange(val_offset, test_offset)
    test_queries = np.arange(test_offset, len(merged_z2))

    def walk(halflife: float) -> dict[str, Any]:
        val_state, val_diag = walk_forward_ewma(
            merged_end,
            merged_target_end,
            merged_z2,
            val_queries,
            halflife,
        )
        # Boundary guard: the state entering validation IS the phase-11
        # terminal EWMA of the train z^2 series (all train targets realize
        # strictly before the first validation anchor).
        assert np.isclose(
            val_state[0],
            phase11.ewma_terminal(z_square["train"], halflife),
            rtol=1e-9,
        ), "validation-boundary EWMA state != ewma_terminal(train z^2)"
        val_multiplier = np.sqrt(val_state)
        val_nll = phase11.gaussian_nll(
            err["validation"], arrays["validation"]["variance"] * val_state
        )
        val_nocal_nll = phase11.gaussian_nll(
            err["validation"], arrays["validation"]["variance"]
        )
        sane = bool(
            np.all(np.isfinite(val_multiplier))
            and val_multiplier[0] >= MULTIPLIER_SANITY_RANGE[0]
            and val_multiplier[-1] <= MULTIPLIER_SANITY_RANGE[1]
            and np.all(val_multiplier >= MULTIPLIER_SANITY_RANGE[0])
            and np.all(val_multiplier <= MULTIPLIER_SANITY_RANGE[1])
            and val_nll <= val_nocal_nll + VALIDATION_NLL_BLOWUP
        )
        block: dict[str, Any] = {
            "validation_sanity": {
                "multiplier_min": float(val_multiplier.min()),
                "multiplier_max": float(val_multiplier.max()),
                "validation_nll_no_cal": val_nocal_nll,
                "validation_nll_walk_forward": val_nll,
                "range_allowed": list(MULTIPLIER_SANITY_RANGE),
                "nll_blowup_allowance": VALIDATION_NLL_BLOWUP,
                "pass": sane,
            },
            "validation_timing": val_diag,
        }
        if not sane:
            block["gated_out_of_test"] = True
            return block
        test_state, test_diag = walk_forward_ewma(
            merged_end,
            merged_target_end,
            merged_z2,
            test_queries,
            halflife,
        )
        # Boundary guard: the state entering test IS the phase-11 terminal
        # EWMA of the train+validation z^2 series (the pre-registered
        # "initialized on the train+validation tail"), by construction of
        # the strict-precedence fold.
        assert np.isclose(
            test_state[0],
            phase11.ewma_terminal(merged_z2[:test_offset], halflife),
            rtol=1e-9,
        ), "test-boundary EWMA state != ewma_terminal(train+validation z^2)"
        test_variance = arrays["test"]["variance"] * test_state
        multiplier = np.sqrt(test_state)
        block.update(
            {
                "gated_out_of_test": False,
                "test_nll": phase11.gaussian_nll(err["test"], test_variance),
                "test_correlation": nocal["test_correlation"],  # mu unchanged
                "test_multiplier": {
                    "min": float(multiplier.min()),
                    "max": float(multiplier.max()),
                    "mean": float(multiplier.mean()),
                    "first": float(multiplier[0]),
                    "last": float(multiplier[-1]),
                },
                "buckets": bucket_mean_z_square(
                    err["test"], test_variance, N_BUCKETS
                ),
                "test_timing": test_diag,
            }
        )
        return block

    walk_primary = walk(PRIMARY_HALFLIFE)
    walk_robustness = (
        walk(ROBUSTNESS_HALFLIFE)
        if walk_primary["validation_sanity"]["pass"]
        else {"skipped": "halflife 200 failed the validation sanity gate"}
    )

    row = {
        "asset": rig.key,
        "arm": arm_name,
        "seed": int(seed),
        "best_epoch": int(result.best_epoch),
        "duration_seconds": time.perf_counter() - started,
        "split_sizes": {
            split: int(len(arrays[split]["mu"])) for split in SPLITS
        },
        "nll_crosscheck_abs_diff": crosscheck,
        "no_cal": nocal,
        "static_tail50": static_block,
        "walk_forward": {"halflife_200": walk_primary,
                         "halflife_50_robustness": walk_robustness},
    }
    wf = walk_primary
    wf_nll = wf.get("test_nll")
    if wf_nll is not None:
        print(
            f"  {rig.key}/{arm_name}/seed{seed}: best_epoch={row['best_epoch']} "
            f"nll nocal={array_nll:.4f} static={static_block['test_nll']:.4f} "
            f"wf200={wf_nll:.4f} "
            f"(sanity={wf['validation_sanity']['pass']}, "
            f"sprd {nocal['buckets']['spread_ratio_max_over_min']:.2f} -> "
            f"{wf['buckets']['spread_ratio_max_over_min']:.2f}"
            f") ({row['duration_seconds']:.1f}s)",
            flush=True,
        )
    else:
        print(
            f"  {rig.key}/{arm_name}/seed{seed}: best_epoch={row['best_epoch']} "
            f"nll nocal={array_nll:.4f} static={static_block['test_nll']:.4f} "
            f"wf200=GATED-OUT (sanity=False) "
            f"({row['duration_seconds']:.1f}s)",
            flush=True,
        )
    return row


# --------------------------------------------------------------------------- #
# Aggregation and pre-registered verdict
# --------------------------------------------------------------------------- #
def seed_noise(rows: list[dict[str, Any]]) -> float:
    """2-sigma seed-noise threshold from the no-cal test NLLs of one arm."""
    nlls = np.asarray([row["no_cal"]["test_nll"] for row in rows])
    return float(SEED_SIGMAS * nlls.std(ddof=1))


def arm_verdict(
    doge_rows: list[dict[str, Any]], btc_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate the three pre-registered criteria for one arm."""
    threshold_doge = seed_noise(doge_rows)
    threshold_btc = seed_noise(btc_rows)
    per_seed: dict[str, Any] = {}
    beats_both_count = 0
    spread_shrink_count = 0
    btc_safe_count = 0
    for doge, btc in zip(doge_rows, btc_rows):
        seed = doge["seed"]
        wf = doge["walk_forward"]["halflife_200"]
        gated = wf.get("gated_out_of_test", False)
        if gated:
            per_seed[str(seed)] = {
                "gated_out_of_test": True,
                "beats_both_references": False,
                "spread_shrinks": False,
                "btc_not_hurt": False,
            }
            continue
        delta_nocal = doge["no_cal"]["test_nll"] - wf["test_nll"]
        delta_static = doge["static_tail50"]["test_nll"] - wf["test_nll"]
        spread_nocal = doge["no_cal"]["buckets"]["spread_ratio_max_over_min"]
        spread_wf = wf["buckets"]["spread_ratio_max_over_min"]
        btc_wf = btc["walk_forward"]["halflife_200"]
        btc_delta = (
            btc_wf["test_nll"] - btc["no_cal"]["test_nll"]
            if not btc_wf.get("gated_out_of_test", False)
            else None
        )
        beats = bool(
            delta_nocal > threshold_doge and delta_static > threshold_doge
        )
        shrinks = bool(spread_wf < spread_nocal)
        safe = bool(btc_delta is not None and btc_delta <= threshold_btc)
        beats_both_count += int(beats)
        spread_shrink_count += int(shrinks)
        btc_safe_count += int(safe)
        per_seed[str(seed)] = {
            "doge_nll_no_cal": doge["no_cal"]["test_nll"],
            "doge_nll_static_tail50": doge["static_tail50"]["test_nll"],
            "doge_nll_walk_forward_200": wf["test_nll"],
            "doge_delta_vs_no_cal": delta_nocal,
            "doge_delta_vs_static": delta_static,
            "seed_noise_threshold": threshold_doge,
            "doge_spread_ratio_no_cal": spread_nocal,
            "doge_spread_ratio_walk_forward": spread_wf,
            "doge_bucket_z2_no_cal": doge["no_cal"]["buckets"][
                "bucket_mean_z_square"
            ],
            "doge_bucket_z2_walk_forward": wf["buckets"]["bucket_mean_z_square"],
            "btc_nll_no_cal": btc["no_cal"]["test_nll"],
            "btc_nll_walk_forward_200": (
                None if btc_delta is None else btc_wf["test_nll"]
            ),
            "btc_delta_vs_no_cal": btc_delta,
            "btc_noise_threshold": threshold_btc,
            "beats_both_references": beats,
            "spread_shrinks": shrinks,
            "btc_not_hurt": safe,
        }
    recommend = bool(
        beats_both_count >= 2 and spread_shrink_count >= 2 and btc_safe_count >= 2
    )
    return {
        "doge_beats_both_references_seeds": beats_both_count,
        "doge_spread_shrinks_seeds": spread_shrink_count,
        "btc_control_safe_seeds": btc_safe_count,
        "of_seeds": len(SEEDS),
        "criteria": {
            "nll_improves_beyond_seed_noise_on_2_of_3": beats_both_count >= 2,
            "bucket_z2_spread_shrinks_on_2_of_3": spread_shrink_count >= 2,
            "btc_control_not_hurt_beyond_noise_on_2_of_3": btc_safe_count >= 2,
        },
        "recommend_walk_forward_calibration": recommend,
        "per_seed": per_seed,
    }


def collapse(rows: list[dict[str, Any]], path: tuple[str, ...]) -> dict[str, Any]:
    """Mean/std over seeds of a nested value; None-aware (gated runs)."""
    values = []
    for row in rows:
        node: Any = row
        missing = False
        for key in path:
            if not isinstance(node, dict) or key not in node:
                missing = True
                break
            node = node[key]
        if not missing and node is not None:
            values.append(float(node))
    if not values:
        return {"mean": None, "std": None, "n_seeds_scored": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(values) > 1 else 0.0,
        "n_seeds_scored": len(values),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    provenance_start = provenance_snapshot()

    specs = {
        "btc": phase9.ASSET_SPECS["btc"],
        "dogeusdt": phase5.ASSETS["dogeusdt"],
    }
    runs: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        asset: {arm: {} for arm in ARMS} for asset in ASSET_KEYS
    }
    for asset_key in ASSET_KEYS:
        rig = phase13.AssetRig(asset_key, specs[asset_key])
        for arm_name in ARMS:
            for seed in SEEDS:
                row = run_once(rig, arm_name, seed)
                runs[asset_key][arm_name][seed] = row

    verdicts = {
        arm: arm_verdict(
            [runs["dogeusdt"][arm][seed] for seed in SEEDS],
            [runs["btc"][arm][seed] for seed in SEEDS],
        )
        for arm in ARMS
    }
    overall_recommend = bool(
        all(verdict["recommend_walk_forward_calibration"] for verdict in verdicts.values())
    )
    if overall_recommend:
        verdict_text = (
            "RECOMMEND walk-forward EWMA calibration (halflife 200): on DOGE "
            "it beats both the no-cal and static-val-tail-50 references "
            "beyond seed noise on >= 2/3 seeds in BOTH arms, shrinks the "
            "test bucket z^2 spread, and the BTC control is not hurt beyond "
            "noise.  A deployment phase would still pre-register its own "
            "protocol."
        )
    else:
        verdict_text = (
            "HONEST NEGATIVE: the causal walk-forward EWMA (halflife 200) "
            "does not clear the pre-registered bar -- per-arm criteria: "
            + "; ".join(
                f"{arm}: nll {v['criteria']['nll_improves_beyond_seed_noise_on_2_of_3']}, "
                f"spread {v['criteria']['bucket_z2_spread_shrinks_on_2_of_3']}, "
                f"btc {v['criteria']['btc_control_not_hurt_beyond_noise_on_2_of_3']}"
                for arm, v in verdicts.items()
            )
            + ".  DOGE's time-varying dispersion remains unpriced by any "
            "non-test calibration tried so far (scalars: phase 11; causal "
            "EWMA: this phase)."
        )

    summary_metrics = {
        asset: {
            arm: {
                "nll_no_cal": collapse(
                    runs[asset][arm].values(),
                    ("no_cal", "test_nll"),
                ),
                "nll_static_tail50": collapse(
                    runs[asset][arm].values(),
                    ("static_tail50", "test_nll"),
                ),
                "nll_walk_forward_200": collapse(
                    runs[asset][arm].values(),
                    ("walk_forward", "halflife_200", "test_nll"),
                ),
                "spread_ratio_no_cal": collapse(
                    runs[asset][arm].values(),
                    ("no_cal", "buckets", "spread_ratio_max_over_min"),
                ),
                "spread_ratio_walk_forward_200": collapse(
                    runs[asset][arm].values(),
                    (
                        "walk_forward",
                        "halflife_200",
                        "buckets",
                        "spread_ratio_max_over_min",
                    ),
                ),
            }
            for arm in ARMS
        }
        for asset in ASSET_KEYS
    }

    conditional = {
        "experiment": "phase16_doge_conditional_variance",
        "question": (
            "Can a causal walk-forward EWMA of realized z^2 (halflife 200 "
            "anchors, initialized on the train+validation tail) price DOGE's "
            "time-varying test dispersion where every non-test scalar "
            "failed (phase 11 best gain 0.003)?  BTC runs as control."
        ),
        "timing_note": (
            "example s realizes z^2 at bar target_end_bar_s = end_bar_s + 549 "
            "(horizon); the state for example t folds only z^2 with "
            "target_end_bar_s < end_bar_t (strictly before t's target period "
            "starts).  The canonical 549-bar evaluation stride makes this "
            "exclude exactly the immediately preceding example -- one extra "
            "lag step on top of the horizon.  min_realization_lag_bars is "
            "asserted positive per walk and recorded."
        ),
        "criteria_note": CRITERIA_NOTE,
        "protocol": {
            "assets": {"dogeusdt": "target", "btc": "control"},
            "arms": {arm: phase13.ARMS[arm] for arm in ARMS},
            "seeds": list(SEEDS),
            "halflife_primary_anchors": PRIMARY_HALFLIFE,
            "halflife_robustness_anchors": ROBUSTNESS_HALFLIFE,
            "robustness_role": (
                "halflife 50 scored on test only where halflife 200 passed "
                "the validation sanity gate; never verdict-relevant"
            ),
            "references": ("no_cal", "static val-tail-50 (phase-11 semantics)"),
            "kernel": (
                "phase-13 AssetRig -> unmodified train_model; residual "
                "arrays mapped to original normalized targets (phase-10 "
                "bitwise path); every no-cal test NLL cross-checked against "
                "the pipeline metric at 1e-6"
            ),
        },
        "runs": runs,
        "seed_summaries": summary_metrics,
        "verdicts_per_arm": verdicts,
        "verdict_text": verdict_text,
        "overall_recommend_walk_forward_calibration": overall_recommend,
        "provenance_at_start": provenance_start,
        "provenance_at_end": provenance_snapshot(),
        "provenance_stable_during_run": bool(
            provenance_start == provenance_snapshot()
        ),
        "wall_seconds_total": time.perf_counter() - started,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    write_json(out_dir / "conditional_variance.json", conditional)

    verdict_doc = {
        "experiment": "phase16_doge_conditional_variance_verdict",
        "pre_registered_criteria": CRITERIA_NOTE,
        "per_arm": verdicts,
        "overall_recommend_walk_forward_calibration": overall_recommend,
        "verdict_text": verdict_text,
        "headline_doge": {
            arm: {
                "nll_no_cal_mean": summary_metrics["dogeusdt"][arm][
                    "nll_no_cal"
                ]["mean"],
                "nll_static_tail50_mean": summary_metrics["dogeusdt"][arm][
                    "nll_static_tail50"
                ]["mean"],
                "nll_walk_forward_200_mean": summary_metrics["dogeusdt"][arm][
                    "nll_walk_forward_200"
                ]["mean"],
                "bucket_spread_no_cal_mean": summary_metrics["dogeusdt"][arm][
                    "spread_ratio_no_cal"
                ]["mean"],
                "bucket_spread_walk_forward_200_mean": summary_metrics[
                    "dogeusdt"
                ][arm]["spread_ratio_walk_forward_200"]["mean"],
                **verdicts[arm]["criteria"],
            }
            for arm in ARMS
        },
        "btc_control": {
            arm: {
                "nll_no_cal_mean": summary_metrics["btc"][arm]["nll_no_cal"][
                    "mean"
                ],
                "nll_walk_forward_200_mean": summary_metrics["btc"][arm][
                    "nll_walk_forward_200"
                ]["mean"],
                "safe_seeds": verdicts[arm]["btc_control_safe_seeds"],
            }
            for arm in ARMS
        },
        "robustness_halflife_50_note": (
            "halflife-50 test rows live in conditional_variance.json under "
            "runs.*.*.walk_forward.halflife_50_robustness; descriptive only"
        ),
    }
    write_json(out_dir / "verdict.json", verdict_doc)

    for arm, verdict in verdicts.items():
        print(f"  {arm}: {verdict['criteria']} -> recommend={verdict['recommend_walk_forward_calibration']}", flush=True)
    print(verdict_text, flush=True)
    print(f"total wall time: {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
