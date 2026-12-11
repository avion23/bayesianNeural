#!/usr/bin/env python3
"""Phase 20: validation-only OLS feature-ladder hillclimb. Script-only; no commits.

PRE-REGISTRATION (frozen before execution, 2026-10-17)
1. Hillclimb is VALIDATION-ONLY and deterministic (closed-form OLS — no seeds). Objective: SUM over the 4 assets of validation Gaussian NLL (normalized units, fit_rv_ols residual variance, i.e. exactly the package baseline's scoring convention). Start champion: RV6. Move set: ADD one horizon from the pool {10, 20, 30, 41, 100, 150, 250, 400, 800, 1000, 1600, 2400, 4000, 6000, 9000, 12000, 16000, 20000}, DROP one current horizon, SWAP one current for one pool horizon. Greedy: evaluate ALL single moves per step (each = refit 4 OLS + val NLL — trivial cost), take the best move iff it improves the objective by > 1e-4 nats; repeat until no improvement or 10 steps. Ties -> prefer smaller ladder. The SHARED ladder across assets is the champion (one recipe — elegance); per-asset optima reported descriptively only.
2. Data/fitting discipline: identical to the incumbent — data loading per scripts/phase15_decision_rule.py's harness, OLS fit on TRAIN anchors/targets only, val NLL on validation anchors. Guard: refit-race checks — the RV6 start champion's val NLL must match the published path (reconcile within 1e-9 against the phase-15 saved predictions' NLL on validation; report the number).
3. Champion -> EXACTLY TWO frozen-rule test applications (the only test reads in this phase), using the phase-15 bootstrap machinery verbatim (10-anchor blocks, B=2000; the rule: pooled delta-NLL CI excludes zero in candidate's favor AND per-asset delta-corr CI lower bound > -0.01):
   (A) POINT SEAT: champion-ladder OLS vs RV6 OLS (reference predictions: results/phase15/predictions/rv6_ols__<asset>.npz).
   (B) UNCERTAINTY SEAT: residual recipe refit on the champion ladder (bayesian_neural.recipe with the champion horizons, 3 seeds 0/1/2, val-tail-50 c calibration exactly as phase-18) vs the current seat predictions (results/phase18/predictions/ — inventory first; reconstruct the identical calibration if needed and document).
   Pre-register both applications NOW, before the climb runs.
4. Honestly report the climb trajectory: every accepted move (horizon added/dropped/swapped, objective before/after), the final champion ladder per step count, and the descriptive per-asset ladders.

Inventory/protocol clarification, fixed before execution: phase15 saves ONLY
test predictions (mu/variance/target/end_time_ns), not validation predictions.
Thus a saved-validation guard is impossible. Report this explicitly, and compare
against its documented lstsq construction on validation plus package fit_rv_ols,
to 1e-9 instead; never relabel a test NLL as validation. Phase18 saves twelve
residual_rv6_cv test NPZs plus four metadata JSONs. BTC selected V0_no_cal;
ETH/BNB/DOGE selected V3_val_tail50. Use the actual installed seat arrays
directly, with seed-matched pairing (do not silently recalibrate BTC).
The challenger uses val-tail-50 on ALL assets as pre-registered.
Bootstrap slots 0 (point), 2 (uncertainty),
independent asset pooling exactly as requested (cross-asset dependence caveat).
Per-asset descriptive optima use the same 10-step climb from RV6, never test.
Exact objective ties prefer fewer columns, then lexicographic horizons.
Feature columns are cached on train/validation anchors only. During residual
training test is replaced by validation, so train_model's automatic diagnostics
cannot expose actual test outcomes. Restore actual test only after fitting c.
Recipe's module-local RV6_HORIZONS is temporarily rebound (no package edits);
f10 inputs and every optimizer setting remain the incumbent's. No grid test
reads. A completed verdict refuses a rerun to prevent repeated applications.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase20_ols_hillclimb.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.phase15_decision_rule as p15  # noqa: E402
import scripts.phase18_conditional_variance as p18  # noqa: E402
from bayesian_neural import recipe  # noqa: E402
from bayesian_neural.baseline import fit_rv_ols, multi_scale_log_rv_features  # noqa: E402
from bayesian_neural.calibration import fit_dispersion_scale  # noqa: E402
from bayesian_neural.data import prepare_data  # noqa: E402

OUT = ROOT / "results/phase20"
PRED = OUT / "predictions"
START = recipe.RV6_HORIZONS
POOL = (10, 20, 30, 41, 100, 150, 250, 400, 800, 1000, 1600, 2400,
        4000, 6000, 9000, 12000, 16000, 20000)
UNIVERSE = tuple(sorted(set(START + POOL)))
ASSETS = p15.ASSET_KEYS


def write(name, obj):
    (OUT / name).write_text(json.dumps(p15.sanitize(obj), indent=2) + "\n")


def moves(ladder):
    current = set(ladder)
    neighbors = set()
    for new in set(POOL) - current:
        neighbors.add(tuple(sorted(current | {new})))
        for old in current:
            neighbors.add(tuple(sorted(current - {old} | {new})))
    for old in current:
        neighbors.add(tuple(sorted(current - {old})))
    return sorted(neighbors, key=lambda x: (len(x), x))


def fit_cached(bank, ladder):
    columns = [0] + [UNIVERSE.index(h) + 1 for h in ladder]
    train, val = (bank[s][:, columns] for s in ("train", "validation"))
    coef = np.linalg.lstsq(train, bank["y_train"], rcond=None)[0]
    var = max(float(np.var(bank["y_train"] - train @ coef)), np.finfo(float).tiny)
    nll = float(p15.nll_per_example(val @ coef, var, bank["y_validation"]).mean())
    return nll, coef, var


def climb(banks):
    cache = {}

    def score(ladder):
        if ladder not in cache:
            cache[ladder] = [fit_cached(b, ladder)[0] for b in banks]
        return float(sum(cache[ladder]))

    champion = START
    trajectory = [{"step": 0, "ladder": START, "objective": score(START)}]
    for step in range(1, 11):
        candidates = moves(champion)
        best = min(candidates, key=lambda h: (score(h), len(h), h))
        before, after = score(champion), score(best)
        if before - after <= 1e-4:
            break
        trajectory.append({"step": step, "ladder": best, "before": before,
                           "objective": after, "improvement": before - after,
                           "added": sorted(set(best) - set(champion)),
                           "dropped": sorted(set(champion) - set(best)),
                           "moves_evaluated": len(candidates)})
        champion = best
        print(f"step {step}: {before:.10f} -> {after:.10f} {champion}", flush=True)
    return {"champion": champion, "trajectory": trajectory,
            "accepted_steps": len(trajectory) - 1, "unique_ladders": len(cache),
            "validation_nll_by_asset": cache[champion],
            "start_validation_nll_by_asset": cache[START]}


def prediction_arrays(result, market, split):
    pred = result.predict(market.close, split)
    return {"mu": pred.location.astype(np.float64),
            "variance": pred.total_variance.astype(np.float64),
            "target": pred.target.astype(np.float64),
            "end_time_ns": getattr(result.data, split).end_time_ns}


def restore_test(result, prepared, market):
    # Build f10 test inputs with precisely the phase-8 incumbent operation order.
    test = p15.phase8.DataBank(market, prepared).raw("f10").test
    residual_test = replace(test, targets=(test.targets - result.rv_ols.predict(
        market.close, test.end_bar) * result.data.normalizer.target_scale).astype(np.float32))
    trained = replace(result.train_result, data=replace(result.train_result.data,
                                                       test=residual_test))
    return replace(result, data=replace(result.data, test=test), train_result=trained)


def application(candidates, references, scales, slot, candidate, reference):
    """Seed-matched phase18 pairing, phase15 kernels unchanged (also for OLS)."""
    per_asset, inputs = {}, [[] for _ in p15.SEEDS]
    for ai, asset in enumerate(ASSETS):
        boots = []
        for seed in p15.SEEDS:
            cand, ref = candidates[asset][seed], references[asset][seed]
            assert np.array_equal(cand["end_time_ns"], ref["end_time_ns"])
            assert np.allclose(cand["target"], ref["target"], atol=1e-7, rtol=0)
            boot = p15.bootstrap_comparison([cand], ref, scales[asset], 10, 2000,
                                          p18.seeded_rng(slot, ai))
            boots.append(boot)
            inputs[seed].append({**boot, "arrays": {
                "candidate_seeds": [cand] * 3, "reference": ref}})
        merged = merge_boots(boots)
        per_asset[asset] = p18.summarize_blocks(merged, asset)
    pooled = [p15.bootstrap_pooled(entries, 10, 2000,
                                  p18.seeded_rng(slot, p15.POOLED_STREAM_KEY))
              for entries in inputs]
    summary = p18.summarize_blocks(merge_boots(pooled), "pooled")
    rule = p15.rule_verdict(candidate, reference, per_asset, summary)
    rule["incumbent"] = reference
    return {"candidate": candidate, "reference": reference, "slot": slot,
            "per_asset": per_asset, "pooled": summary, "rule_application": rule}


def merge_boots(boots):
    return {**boots[0], **{field: {metric: np.column_stack([
        b[field][metric][:, 0] for b in boots]) if field == "draws" else np.array([
            b[field][metric][0] for b in boots])
        for metric in boots[0][field]} for field in ("draws", "points")}}


def main():
    if (OUT / "verdict.json").exists():
        raise SystemExit("Completed frozen applications already exist; refusing rerun.")
    PRED.mkdir(parents=True, exist_ok=True)
    inventory = sorted(p.name for p in (ROOT / "results/phase18/predictions").iterdir())
    # Metadata only: no test prediction values are opened before selection.
    seat = {a: json.loads((ROOT / f"results/phase18/predictions/cache__{a}.json").read_text())
            for a in ASSETS}
    seat_variants = {a: m["winner_variant"] for a, m in seat.items()}
    write("preregistration.json", {"docstring": __doc__, "phase18_inventory": inventory,
                                  "seat_variants": seat_variants,
                                  "script_sha256": p15.sha256(Path(__file__))})
    banks, guards, scales = {}, {}, {}
    for asset in ASSETS:
        market, _ = p15.phase5.load_market(p15.ASSET_SPECS[asset])
        data = prepare_data(market, p15.phase8.base_config())
        bank = {}
        for split in ("train", "validation"):
            part = getattr(data, split)
            cols = multi_scale_log_rv_features(market.close, horizons_bars=UNIVERSE,
                                               anchors=part.end_bar)
            bank[split] = np.column_stack((np.ones(len(cols)), cols))
            bank[f"y_{split}"] = np.asarray(data.normalizer.normalize_targets(part.targets),
                                            dtype=np.float64)
        nll = fit_cached(bank, START)[0]
        ols = fit_rv_ols(market.close, horizons_bars=START, anchors=data.train.end_bar,
                         targets=bank["y_train"])
        package_nll = float(p15.nll_per_example(ols.predict(market.close,
            data.validation.end_bar), ols.residual_variance, bank["y_validation"]).mean())
        # phase15.rv_ols_arrays's validation-only design/lstsq path, no test access.
        designs = [np.column_stack((np.ones(len(getattr(data, s))),
            multi_scale_log_rv_features(market.close, horizons_bars=START,
                                       anchors=getattr(data, s).end_bar)))
                   for s in ("train", "validation")]
        coef = np.linalg.lstsq(designs[0], bank["y_train"], rcond=None)[0]
        var = np.var(bank["y_train"] - designs[0] @ coef)
        published_path = float(p15.nll_per_example(designs[1] @ coef, var,
                                                  bank["y_validation"]).mean())
        guards[asset] = {"start_val_nll": nll, "package_val_nll": package_nll,
                         "phase15_reconstructed_val_nll": published_path,
                         "max_abs_diff": max(abs(nll-package_nll), abs(nll-published_path)),
                         "saved_validation_guard": "unavailable: phase15 NPZs are test-only"}
        assert guards[asset]["max_abs_diff"] <= 1e-9
        scales[asset] = float(data.normalizer.target_scale)
        banks[asset] = bank
        print(f"{asset}: RV6 validation NLL {nll:.12f}; guard {guards[asset]}", flush=True)
        del market, data
    shared = climb(list(banks.values()))
    descriptive = {a: climb([b]) for a, b in banks.items()}
    champion = tuple(shared["champion"])
    write("hillclimb.json", {"date": "2026-10-17", "shared": shared,
                             "descriptive_per_asset": descriptive, "guards": guards,
                             "phase18_inventory": inventory, "test_access_before_freeze": False})
    point, residual, refs_point, refs_residual, fits = {}, {}, {}, {}, {}
    # Champion is now frozen; these are the only two test applications.
    for asset in ASSETS:
        market, _ = p15.phase5.load_market(p15.ASSET_SPECS[asset])
        data = prepare_data(market, p15.phase8.base_config())
        ols = fit_rv_ols(market.close, horizons_bars=champion, anchors=data.train.end_bar,
                         targets=banks[asset]["y_train"])
        arr = {"mu": ols.predict(market.close, data.test.end_bar),
               "variance": np.full(len(data.test), ols.residual_variance),
               "target": data.normalizer.normalize_targets(data.test.targets).astype(np.float64),
               "end_time_ns": data.test.end_time_ns}
        point[asset] = [arr] * 3  # deterministic arm, not three independent fits
        p15.save_arrays(PRED / f"champion_ols__{asset}.npz", arr, {"horizons": champion})
        ref = p15.load_arrays(ROOT / f"results/phase15/predictions/rv6_ols__{asset}.npz")
        refs_point[asset] = [ref] * 3
        residual[asset], refs_residual[asset], fits[asset] = [], [], {}
        for seed in p15.SEEDS:
            recipe.RV6_HORIZONS = champion
            try:
                trained = recipe.train_residual_recipe(p15.arm_config(p15.BNN_ARMS[
                    "residual_rv6"], seed), market.close,
                    data=replace(data, test=data.validation), calibrate_tail_fraction=None)
            finally:
                recipe.RV6_HORIZONS = START
            val = prediction_arrays(trained, market, "validation")
            c = fit_dispersion_scale((val["target"]-val["mu"])/np.sqrt(val["variance"]),
                                     tail_fraction=0.5)
            trained = restore_test(trained, data, market)
            arr = prediction_arrays(trained, market, "test")
            arr["variance"] *= c
            residual[asset].append(arr)
            p15.save_arrays(PRED / f"champion_residual__{asset}__seed{seed}.npz", arr,
                            {"horizons": champion, "c": c})
            refs_residual[asset].append(p15.load_arrays(ROOT /
                f"results/phase18/predictions/residual_rv6_cv__{asset}__seed{seed}.npz"))
            fits[asset][seed] = {"c": c, "best_epoch": trained.train_result.best_epoch}
            print(f"{asset} seed {seed}: fitted c={c:.9f}", flush=True)
    applications = {
        "point": application(point, refs_point, scales, 0, "champion_ols", "rv6_ols"),
        "uncertainty": application(residual, refs_residual, scales, 2,
                                   "champion_residual_tail50", "residual_rv6_cv_tail50")}
    passes = {k: v["rule_application"]["candidate_replaces_incumbent"]
              for k, v in applications.items()}
    write("verdict.json", {"date": "2026-10-17", "champion": champion,
                           "applications": applications, "reseated": passes,
                           "calibration_fits": fits, "frozen_rule_applications": 2,
                           "verdict": "new incumbent(s)" if any(passes.values())
                           else "negative: neither incumbent replaced",
                           "caveat": "Independent pooling ignores cross-asset dependence; "
                           "saved-validation guard unavailable, reconstructed guard used."})
    print(json.dumps(p15.sanitize(passes)), flush=True)


if __name__ == "__main__":
    main()
