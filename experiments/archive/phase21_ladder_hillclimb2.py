#!/usr/bin/env python3
"""Phase 21: deeper validation-only OLS ladder hillclimb; script-only, no commits.

PRE-REGISTRATION (verbatim task protocol, frozen before running, 2026-10-17)
1. Start champion: the phase-20 ladder above. Objective: summed 4-asset validation Gaussian NLL (identical harness/scoring to phase 20 — import its functions; guards: reproduce the phase-20 champion's validation objective to within 1e-9 before climbing).
2. Extended horizon pool: {5, 7, 15, 20, 30, 41, 50, 60, 70, 100, 120, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1200, 1300, 1600, 1647, 2000, 2400, 3000, 4000, 5000, 6000, 9000, 12000, 15000, 18000, 20000, 24000} (union with the current champion's horizons).
3. Move set per step: exhaustive single ADD/DROP/SWAP over the pool PLUS exhaustive PAIR-ADD (all C(pool,2)) and PAIR-SWAP (champion horizon x pool). Estimated ~1,100 evaluations/step x 4 lstsq fits — trivially fast in numpy; measure and report the per-step wall time. Accept the best move iff improvement > 1e-4; ties -> smaller ladder; repeat until no improving move or 20 steps.
4. EXACTLY TWO pre-registered frozen-rule test applications after selection (phase-15 bootstrap kernels, 10-anchor blocks, B=2000):
   (A) POINT SEAT: new champion OLS vs the phase-20 champion (reference predictions results/phase20/predictions/champion_ols__<asset>.npz).
   (B) UNCERTAINTY SEAT: residual recipe refit on the new champion ladder (bayesian_neural.recipe, 3 seeds, val-tail-50 c on every asset, phase-18 comparison composition) vs the phase-18 installed arrays.
5. Report whether the phase-20 champion was a local optimum under the richer move set, the full trajectory, and the per-step wall times.

Operational clarification fixed before execution: "above" means the starting
ladder 30/100/250/400/800/1000/1600/1647/2400/9000/20000. PAIR-SWAP is interpreted
as exchanging TWO current horizons for TWO absent pool horizons (Cartesian
product of current pairs and absent pool pairs). This is genuinely deeper than
single swaps; a single current horizon x single pool horizon is already SWAP.
Consequently the ~1,100 estimate understates the actual neighborhood; report
actual counts, never prune it. PAIR-ADD includes all pool pairs; pairs overlapping
the champion reduce to singles/no-op and are deduplicated. Exact objective ties
prefer smaller ladders then lexicographic horizons. No per-asset ladder search.

Import phase20's fit_cached, scoring, test restoration and application functions,
rebinding its feature-universe global only for cached train/validation fits.
Guard against the SAVED phase20 validation objective AND per-asset values before
any search; independently verify package OLS. No test arrays are opened until
the champion is frozen in hillclimb.json. Phase18 installed composition must be
BTC V0_no_cal, others V3_val_tail50; load those exact saved arrays unchanged.
Training uses validation placeholders for test diagnostics until c is fitted.
Seeds 0/1/2, incumbent recipe settings unchanged; bootstrap slots 0/2, B=2000,
10-anchor blocks. Independent-asset pooling has the phase20 dependence caveat.
Refuse reruns after verdict (or a partial test-stage run); selection checkpoints
are diagnostic, not alternate test applications. No package/test edits.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase21_ladder_hillclimb2.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.phase20_ols_hillclimb as p20  # noqa: E402

p15 = p20.p15
OUT = ROOT / "results/phase21"
PRED = OUT / "predictions"
START = (30, 100, 250, 400, 800, 1000, 1600, 1647, 2400, 9000, 20000)
POOL = (5, 7, 15, 20, 30, 41, 50, 60, 70, 100, 120, 150, 200, 250,
        300, 400, 500, 650, 800, 1000, 1200, 1300, 1600, 1647, 2000,
        2400, 3000, 4000, 5000, 6000, 9000, 12000, 15000, 18000, 20000, 24000)
UNIVERSE = tuple(sorted(set(POOL) | set(START)))


def write(name, obj):
    (OUT / name).write_text(json.dumps(p15.sanitize(obj), indent=2) + "\n")


def moves(ladder):
    """All single moves, two-adds and two-for-two swaps, no duplicate/no-op."""
    current = set(ladder)
    absent = sorted(set(UNIVERSE) - current)
    neighbors = set()
    for new in absent:
        neighbors.add(tuple(sorted(current | {new})))
        for old in ladder:
            neighbors.add(tuple(sorted(current - {old} | {new})))
    if len(current) > 1:
        for old in ladder:
            neighbors.add(tuple(sorted(current - {old})))
    for pair in combinations(absent, 2):
        neighbors.add(tuple(sorted(current | set(pair))))
        for old_pair in combinations(ladder, 2):
            neighbors.add(tuple(sorted(current - set(old_pair) | set(pair))))
    return sorted(neighbors, key=lambda h: (len(h), h))


def climb(banks):
    cache = {}

    def score(ladder):
        if ladder not in cache:
            cache[ladder] = [p20.fit_cached(bank, ladder)[0] for bank in banks]
        return float(sum(cache[ladder]))

    champion = START
    trajectory = [{"step": 0, "ladder": START, "objective": score(START)}]
    steps = []
    stopped = "20-step cap (not certified locally optimal)"
    for step in range(1, 21):
        start_time = perf_counter()
        previous_count = len(cache)
        candidates = moves(champion)
        best = min(candidates, key=lambda h: (score(h), len(h), h))
        before, after = score(champion), score(best)
        accepted = before - after > 1e-4
        added, dropped = sorted(set(best) - set(champion)), sorted(set(champion) - set(best))
        entry = {"step": step, "before": before, "objective": after,
                 "improvement": before - after, "ladder": best,
                 "added": added, "dropped": dropped, "accepted": accepted,
                 "moves_evaluated": len(candidates), "new_fits_per_asset": len(cache)-previous_count,
                 "wall_seconds": perf_counter()-start_time}
        steps.append(entry)
        print(json.dumps(p15.sanitize(entry)), flush=True)
        if not accepted:
            stopped = "no improvement > 1e-4 under exhaustive richer neighborhood"
            break
        trajectory.append(entry)
        champion = best
        write("selection_checkpoint.json", {"trajectory": trajectory, "steps": steps})
    return {"champion": champion, "trajectory": trajectory, "steps": steps,
            "accepted_steps": len(trajectory)-1, "unique_ladders": len(cache),
            "validation_nll_by_asset": cache[champion],
            "start_validation_nll_by_asset": cache[START],
            "phase20_locally_optimal": not steps[0]["accepted"],
            "final_locally_optimal_at_threshold": not steps[-1]["accepted"],
            "stop_reason": stopped}


def main():
    if (OUT / "verdict.json").exists() or (OUT / "test_stage_started.json").exists():
        raise SystemExit("Frozen test applications already started; refusing rerun.")
    PRED.mkdir(parents=True, exist_ok=True)
    start_time = perf_counter()
    published = json.loads((ROOT / "results/phase20/hillclimb.json").read_text())["shared"]
    assert tuple(published["champion"]) == START
    seat = {a: json.loads((ROOT / f"results/phase18/predictions/cache__{a}.json").read_text())[
        "winner_variant"] for a in p20.ASSETS}
    assert seat == {a: "V0_no_cal" if a == "btc" else "V3_val_tail50" for a in p20.ASSETS}
    write("preregistration.json", {"date": "2026-10-17", "docstring": __doc__,
          "script_sha256": p15.sha256(Path(__file__)), "seat_variants": seat,
          "pair_swap_definition": "two current x two absent horizons, exhaustive"})
    banks, guards, scales = {}, {}, {}
    original_universe = p20.UNIVERSE
    p20.UNIVERSE = UNIVERSE
    try:
        for ai, asset in enumerate(p20.ASSETS):
            market, _ = p15.phase5.load_market(p15.ASSET_SPECS[asset])
            data = p20.prepare_data(market, p15.phase8.base_config())
            bank = {}
            for split in ("train", "validation"):
                part = getattr(data, split)
                features = p20.multi_scale_log_rv_features(
                    market.close, horizons_bars=UNIVERSE, anchors=part.end_bar)
                bank[split] = np.column_stack((np.ones(len(features)), features))
                bank[f"y_{split}"] = np.asarray(
                    data.normalizer.normalize_targets(part.targets), dtype=np.float64)
            nll = p20.fit_cached(bank, START)[0]
            ols = p20.fit_rv_ols(market.close, horizons_bars=START,
                               anchors=data.train.end_bar, targets=bank["y_train"])
            package_nll = float(p15.nll_per_example(ols.predict(market.close,
                data.validation.end_bar), ols.residual_variance, bank["y_validation"]).mean())
            saved = published["validation_nll_by_asset"][ai]
            guards[asset] = {"reproduced": nll, "saved_phase20": saved,
                             "package": package_nll,
                             "max_abs_diff": max(abs(nll-saved), abs(nll-package_nll))}
            assert guards[asset]["max_abs_diff"] <= 1e-9
            banks[asset] = bank
            scales[asset] = float(data.normalizer.target_scale)
            print(f"{asset} validation guard: {guards[asset]}", flush=True)
            del market, data
        objective = sum(g["reproduced"] for g in guards.values())
        saved_objective = published["trajectory"][-1]["objective"]
        assert abs(objective-saved_objective) <= 1e-9
        shared = climb(list(banks.values()))
    finally:
        p20.UNIVERSE = original_universe
    champion = tuple(shared["champion"])
    write("hillclimb.json", {"date": "2026-10-17", "shared": shared, "guards": guards,
          "objective_guard": {"reproduced": objective, "saved_phase20": saved_objective,
                              "abs_diff": abs(objective-saved_objective)},
          "test_access_before_freeze": False, "seat_variants": seat})
    write("test_stage_started.json", {"champion": champion, "applications": 2})
    point, residual, refs_point, refs_residual, fits = {}, {}, {}, {}, {}
    original_horizons = p20.recipe.RV6_HORIZONS
    for asset in p20.ASSETS:
        market, _ = p15.phase5.load_market(p15.ASSET_SPECS[asset])
        data = p20.prepare_data(market, p15.phase8.base_config())
        ols = p20.fit_rv_ols(market.close, horizons_bars=champion,
                           anchors=data.train.end_bar, targets=banks[asset]["y_train"])
        arr = {"mu": ols.predict(market.close, data.test.end_bar),
               "variance": np.full(len(data.test), ols.residual_variance),
               "target": data.normalizer.normalize_targets(data.test.targets).astype(np.float64),
               "end_time_ns": data.test.end_time_ns}
        point[asset] = [arr] * 3
        p15.save_arrays(PRED / f"champion_ols__{asset}.npz", arr, {"horizons": champion})
        refs_point[asset] = [p15.load_arrays(ROOT /
            f"results/phase20/predictions/champion_ols__{asset}.npz")] * 3
        residual[asset], refs_residual[asset], fits[asset] = [], [], {}
        for seed in p15.SEEDS:
            p20.recipe.RV6_HORIZONS = champion
            try:
                trained = p20.recipe.train_residual_recipe(p15.arm_config(p15.BNN_ARMS[
                    "residual_rv6"], seed), market.close,
                    data=replace(data, test=data.validation), calibrate_tail_fraction=None)
            finally:
                p20.recipe.RV6_HORIZONS = original_horizons
            val = p20.prediction_arrays(trained, market, "validation")
            c = p20.fit_dispersion_scale((val["target"]-val["mu"])/np.sqrt(val["variance"]),
                                         tail_fraction=0.5)
            trained = p20.restore_test(trained, data, market)
            arr = p20.prediction_arrays(trained, market, "test")
            arr["variance"] *= c
            residual[asset].append(arr)
            p15.save_arrays(PRED / f"champion_residual__{asset}__seed{seed}.npz", arr,
                            {"horizons": champion, "c": c})
            refs_residual[asset].append(p15.load_arrays(ROOT /
                f"results/phase18/predictions/residual_rv6_cv__{asset}__seed{seed}.npz"))
            fits[asset][seed] = {"c": c, "best_epoch": trained.train_result.best_epoch}
            print(f"{asset} seed {seed}: fitted c={c:.9f}", flush=True)
    applications = {
        "point": p20.application(point, refs_point, scales, 0,
                                 "phase21_champion_ols", "phase20_champion_ols"),
        "uncertainty": p20.application(residual, refs_residual, scales, 2,
                                       "phase21_champion_residual_tail50", "residual_rv6_cv")}
    passes = {k: v["rule_application"]["candidate_replaces_incumbent"]
              for k, v in applications.items()}
    write("verdict.json", {"date": "2026-10-17", "champion": champion,
          "applications": applications, "reseated": passes,
          "calibration_fits": fits, "phase18_seat_variants": seat,
          "frozen_rule_applications": 2, "wall_seconds": perf_counter()-start_time,
          "verdict": "new incumbent(s)" if any(passes.values()) else "neither incumbent replaced",
          "caveat": "Independent asset pooling ignores cross-asset dependence."})
    print(json.dumps(passes), flush=True)


if __name__ == "__main__":
    main()
