> [!NOTE]
> Historical pre-v5.2 pure-NPN record. Superseded by the Stein–Weierstrass PFP, 11-node Gauss–Hermite variance head, and `summary_skip` design in [README.md](../../README.md) and [mathematics.md](../mathematics.md).

# Leaderboard (FROZEN pre-registration)

This file is the project's pre-registered decision record. The rule below was frozen before the first bootstrap intervals were computed (phase 15); later phases append rows and never re-read grid tests into the decision.

## Decision rule (verbatim, frozen)

> A candidate replaces the incumbent iff: the pooled 10-anchor-block bootstrap 95% CI on delta-NLL excludes zero in the candidate's favor AND the delta-corr CI lower bound is above -0.01 on every asset. Incumbents: RV6 OLS for point forecasts; raw f10 for uncertainty claims. Every future phase lands one pre-registered row; no grid test reads.

Mechanics: 10-anchor blocks of consecutive test anchors (10 x 549 one-minute bars ~ 3.8 days), B = 2000 paired resamples, deltas = candidate - reference; the CI is the percentile interval of the per-draw seed-mean delta (per-seed CIs are in results/phase15/bootstrap.json). Pooling concatenates per-asset resampled block indices into one anchor multiset per draw. 'In the candidate's favor' for NLL/CRPS = CI below zero; the correlation gate uses per-asset delta-corr CI lower bounds.

Pooling assumption: the recorded intervals resample assets independently, although cross-asset loss dependence exists (BTC-ETH r ~0.39, synchronized/independent variance ratio ~1.42). Independent pooling can understate true variance by up to that measured ratio. Recorded decisions were re-checked under synchronized calendar-block pooling where it matters (the phase-15 negative survives); future uncertainty statements must pre-register synchronized pooling.

Promotion references must match the recorded seat (phase-19's raw_f10->climatology branch predates the phase-18 seat change and is retained as a diagnostic; it was never applied).

## Leaderboard

Seed-mean +- seed-std over seeds 0/1/2 (deterministic references: single value). NLL in normalized target units, CRPS in raw-return units. Pooled delta-CRPS in the phase-15 artifact is in raw units (unit-incoherent across assets, descriptive only; the frozen gates use normalized delta-NLL and unit-free delta-corr); the pooling is normalized going forward (phase-15 script updated).

Presentation note (restructured 2026-10-17, no numbers changed): the pooled delta-NLL CI is a POOLED quantity and is rendered ONCE per comparison in the rule-applications block below the table; per-asset rows carry per-asset quantities only (dcorr-lo). Per-asset delta-NLL CIs live in "Comparison intervals".

| arm | asset | corr | NLL | CRPS | dcorr-lo (this asset, as candidate) | date | artifact |
|---|---|---|---|---|---|---|---|
| residual_rv6 | btc | 0.6784 +- 0.0105 | 0.9999 +- 0.0201 | 0.4108 +- 0.0081 | vs rv6_ols -0.0168; vs har3_ols +0.0484 | 2026-10-17 | `results/phase15/predictions/residual_rv6__btc__seed*.npz` |
| raw_f10 | btc | 0.3099 +- 0.0173 | 1.2683 +- 0.0463 | 0.7000 +- 0.0437 | vs climatology +0.2671 | 2026-10-17 | `results/phase15/predictions/raw_f10__btc__seed*.npz` |
| raw_f6 | btc | 0.4356 +- 0.0240 | 1.1951 +- 0.0195 | 0.5324 +- 0.0079 | vs rv6_ols -0.2935 | 2026-10-17 | `results/phase15/predictions/raw_f6__btc__seed*.npz` |
| rv6_ols | btc | 0.6900 | 0.9726 | 0.4048 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__btc.npz` |
| har3_ols | btc | 0.6154 | 1.0727 | 0.4427 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__btc.npz` |
| climatology | btc | 0.0000 | 1.5201 | 0.7000 | - | 2026-10-17 | `results/phase15/predictions/climatology__btc.npz` |
| residual_rv6 | ethusdt | 0.6334 +- 0.0039 | 0.9964 +- 0.0119 | 0.3621 +- 0.0019 | vs rv6_ols -0.0185; vs har3_ols +0.0259 | 2026-10-17 | `results/phase15/predictions/residual_rv6__ethusdt__seed*.npz` |
| raw_f10 | ethusdt | 0.2144 +- 0.0111 | 1.5069 +- 0.0858 | 0.7816 +- 0.1178 | vs climatology +0.1643 | 2026-10-17 | `results/phase15/predictions/raw_f10__ethusdt__seed*.npz` |
| raw_f6 | ethusdt | 0.4223 +- 0.0282 | 1.2682 +- 0.0516 | 0.5244 +- 0.0188 | vs rv6_ols -0.2763 | 2026-10-17 | `results/phase15/predictions/raw_f6__ethusdt__seed*.npz` |
| rv6_ols | ethusdt | 0.6454 | 0.9259 | 0.3468 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__ethusdt.npz` |
| har3_ols | ethusdt | 0.5915 | 0.9859 | 0.3694 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__ethusdt.npz` |
| climatology | ethusdt | 0.0000 | 1.3074 | 0.5142 | - | 2026-10-17 | `results/phase15/predictions/climatology__ethusdt.npz` |
| residual_rv6 | bnbusdt | 0.7746 +- 0.0019 | 0.8877 +- 0.0062 | 0.3360 +- 0.0046 | vs rv6_ols -0.0104; vs har3_ols +0.0114 | 2026-10-17 | `results/phase15/predictions/residual_rv6__bnbusdt__seed*.npz` |
| raw_f10 | bnbusdt | 0.3802 +- 0.0258 | 1.2348 +- 0.0397 | 0.5436 +- 0.0273 | vs climatology +0.3445 | 2026-10-17 | `results/phase15/predictions/raw_f10__bnbusdt__seed*.npz` |
| raw_f6 | bnbusdt | 0.4694 +- 0.0148 | 1.2189 +- 0.0564 | 0.4917 +- 0.0250 | vs rv6_ols -0.3558 | 2026-10-17 | `results/phase15/predictions/raw_f6__bnbusdt__seed*.npz` |
| rv6_ols | bnbusdt | 0.7816 | 0.8582 | 0.3339 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__bnbusdt.npz` |
| har3_ols | bnbusdt | 0.7547 | 0.9179 | 0.3526 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__bnbusdt.npz` |
| climatology | bnbusdt | 0.0000 | 2.0357 | 0.9593 | - | 2026-10-17 | `results/phase15/predictions/climatology__bnbusdt.npz` |
| residual_rv6 | dogeusdt | 0.7291 +- 0.0043 | 0.7744 +- 0.0386 | 0.3426 +- 0.0100 | vs rv6_ols -0.0259; vs har3_ols +0.0121 | 2026-10-17 | `results/phase15/predictions/residual_rv6__dogeusdt__seed*.npz` |
| raw_f10 | dogeusdt | 0.1715 +- 0.0526 | 1.2971 +- 0.0682 | 0.8522 +- 0.0905 | vs climatology +0.0943 | 2026-10-17 | `results/phase15/predictions/raw_f10__dogeusdt__seed*.npz` |
| raw_f6 | dogeusdt | 0.5189 +- 0.0171 | 1.1649 +- 0.0748 | 0.5185 +- 0.0156 | vs rv6_ols -0.2778 | 2026-10-17 | `results/phase15/predictions/raw_f6__dogeusdt__seed*.npz` |
| rv6_ols | dogeusdt | 0.7456 | 0.7072 | 0.3251 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__dogeusdt.npz` |
| har3_ols | dogeusdt | 0.7039 | 0.7671 | 0.3461 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__dogeusdt.npz` |
| climatology | dogeusdt | 0.0000 | 1.1843 | 0.5043 | - | 2026-10-17 | `results/phase15/predictions/climatology__dogeusdt.npz` |

### Rule applications (pooled delta-NLL 95% CIs -- rendered once per comparison)

The pooled CI is stated here ONCE per comparison and is not repeated on per-asset rows. Gate 2 reads the per-asset dcorr-lo column above; per-asset delta-NLL CIs are in "Comparison intervals".

| comparison | pooled dNLL 95% CI | gate 1: excludes 0 in candidate's favor | gate 2: every per-asset dcorr-lo > -0.01 |
|---|---|---|---|
| residual_rv6_vs_rv6_ols | [+0.0358, +0.0593] | no | no |
| residual_rv6_vs_har3_ols | [-0.0369, -0.0086] | yes | yes |
| raw_f10_vs_climatology | [-0.2631, -0.1409] | yes | yes |
| raw_f6_vs_rv6_ols | [+0.3052, +0.3799] | no | no |

Straw-man note: raw_f10_vs_climatology certifies the uncertainty claim (climatology is a straw man, not an incumbent); residual_rv6_vs_har3_ols and raw_f6_vs_rv6_ols are diagnostic comparisons reported through the same rule.

## Comparison intervals (pooled + per asset)

### residual rv6 vs rv6 ols

- pooled: dNLL seed-mean +0.0480 (95% CI [+0.0358, +0.0593]), P[favors candidate] 0.000; dcorr seed-mean -0.0046 (95% CI [-0.0055, -0.0037]); dCRPS seed-mean +0.0100 (95% CI [+0.0073, +0.0124])
- btc: dNLL +0.0273 (95% CI [-0.0004, +0.0516]), dcorr -0.0116 (95% CI [-0.0168, -0.0069])
- ethusdt: dNLL +0.0707 (95% CI [+0.0461, +0.0934]), dcorr -0.0120 (95% CI [-0.0185, -0.0055])
- bnbusdt: dNLL +0.0295 (95% CI [+0.0089, +0.0524]), dcorr -0.0071 (95% CI [-0.0104, -0.0042])
- dogeusdt: dNLL +0.0678 (95% CI [+0.0461, +0.0912]), dcorr -0.0169 (95% CI [-0.0259, -0.0096])

### residual rv6 vs har3 ols

- pooled: dNLL seed-mean -0.0225 (95% CI [-0.0369, -0.0086]), P[favors candidate] 0.999; dcorr seed-mean +0.0101 (95% CI [+0.0081, +0.0124]); dCRPS seed-mean -0.0153 (95% CI [-0.0193, -0.0114])
- btc: dNLL -0.0727 (95% CI [-0.1050, -0.0420]), dcorr +0.0630 (95% CI [+0.0484, +0.0828])
- ethusdt: dNLL +0.0108 (95% CI [-0.0192, +0.0397]), dcorr +0.0418 (95% CI [+0.0259, +0.0599])
- bnbusdt: dNLL -0.0305 (95% CI [-0.0570, +0.0003]), dcorr +0.0199 (95% CI [+0.0114, +0.0298])
- dogeusdt: dNLL +0.0076 (95% CI [-0.0176, +0.0323]), dcorr +0.0252 (95% CI [+0.0121, +0.0404])

### raw f10 vs climatology

- pooled: dNLL seed-mean -0.1997 (95% CI [-0.2631, -0.1409]), P[favors candidate] 1.000; dcorr seed-mean -0.1618 (95% CI [-0.1890, -0.1367]); dCRPS seed-mean +0.0353 (95% CI [-0.0131, +0.0853])
- btc: dNLL -0.2518 (95% CI [-0.3665, -0.1250]), dcorr +0.3099 (95% CI [+0.2671, +0.3509])
- ethusdt: dNLL +0.1978 (95% CI [+0.0828, +0.3136]), dcorr +0.2150 (95% CI [+0.1643, +0.2646])
- bnbusdt: dNLL -0.8001 (95% CI [-0.9559, -0.6497]), dcorr +0.3801 (95% CI [+0.3445, +0.4133])
- dogeusdt: dNLL +0.1177 (95% CI [+0.0324, +0.2023]), dcorr +0.1664 (95% CI [+0.0943, +0.2357])

### raw f6 vs rv6 ols

- pooled: dNLL seed-mean +0.3412 (95% CI [+0.3052, +0.3799]), P[favors candidate] 0.000; dcorr seed-mean -0.1411 (95% CI [-0.1581, -0.1249]); dCRPS seed-mean +0.1630 (95% CI [+0.1462, +0.1808])
- btc: dNLL +0.2225 (95% CI [+0.1716, +0.2775]), dcorr -0.2544 (95% CI [-0.2935, -0.2131])
- ethusdt: dNLL +0.3420 (95% CI [+0.2830, +0.4008]), dcorr -0.2235 (95% CI [-0.2763, -0.1685])
- bnbusdt: dNLL +0.3623 (95% CI [+0.2593, +0.4718]), dcorr -0.3130 (95% CI [-0.3558, -0.2655])
- dogeusdt: dNLL +0.4596 (95% CI [+0.3962, +0.5244]), dcorr -0.2277 (95% CI [-0.2778, -0.1760])

## Standing claims through the rule

1. "residual-RV6 ties RV6 OLS on points" -> **FAILS**. Pooled seed-mean dNLL +0.0480 (95% CI [+0.0358, +0.0593]), pooled dcorr -0.0046. Both gates fail: the pooled delta-NLL CI does not exclude zero in the candidate's favor AND the delta-corr gate fails on at least one asset, so the 'tie' cannot be claimed as a win -- the point incumbent is unchanged.

2. "raw f10's per-example sigma beats climatology" -> **SURVIVES**. Pooled seed-mean dNLL vs climatology -0.1997 (95% CI [-0.2631, -0.1409]); delta-corr CI lower bounds above -0.01 on every asset: True. The rule is evaluated against the climatology straw man (not an incumbency change): pass = the per-example sigma carries real uncertainty information beyond a constant train-variance Gaussian.

## Incumbents after phase 15

- Point forecasts: rv6_ols (replacement attempted by residual_rv6 -> incumbent holds).
- Uncertainty claims: raw_f10 (the phase-15 evidence is the climatology comparison above; the incumbency is unchanged by construction here).

## Wiring proof (BTC reproduction gate)

- raw_f6: raw f6 3-seed mean corr/NLL vs published (0.4356/1.1951) (all matched: True).
- residual_rv6: residual-RV6 3-seed mean corr/NLL (and corr std) vs published (0.6784 +- 0.0105 / 0.9999) (all matched: True).
- rv6_ols: RV6 OLS corr/NLL/CRPS vs the phase-8 linear probe (0.6900/0.9726/0.4048) (all matched: True).

Array-vs-package metric guards: all matched = True (tolerance 1e-09); per-cell diffs in results/phase15/predictions/cache__*.json.

Run: 2026-10-17, seeds [0, 1, 2], B = 2000 draws, block = 10 anchors, wall 148s, numpy 2.5.3, torch 2.14.1.

## Phase 17 -- the ONE pre-registered challenge: residual-RV6 at kl_weight=1.0 (2026-10-17)

Phase 14 flagged one candidate that reached the point incumbent's numbers: residual-RV6 retrained at kl_weight=1.0, BTC corr 0.6899 / NLL 0.9660 vs incumbent RV6 OLS 0.6900 / 0.9726 (results/phase14/summary.json). Phase 17 pre-registered (script docstring, written BEFORE the run) the single challenge that hope earned: the exact phase-8/15 residual-RV6 recipe with the one switch kl_weight 0.1 -> 1.0 (kl_warmup_epochs=0, epochs=100, patience=40, min_epochs=10, window 61, RV6 = trailing log-RV at 61/183/549/1647/2745/12078 bars, train-only OLS residualizer, clipfix regime), one arm, 4 assets x 3 seeds (0/1/2), no grid, one test read. Reference = the SAVED phase-15 RV6 OLS predictions (`results/phase15/predictions/rv6_ols__<asset>.npz`), loaded read-only, never refit. Bootstrap = the phase-15 functions reused verbatim (block = 10 anchors, B = 2000, master seed 152026, comparison slot 0, pooled stream 999).

Reproduction gate (PASSED before any kl=1.0 number was trusted): at kl_weight=0.1 the OFF switch reproduces the phase-15 residual_rv6 BTC per-seed rows BITWISE -- mu/variance/target/end_time_ns np.array_equal to `results/phase15/predictions/residual_rv6__btc__seed{0,1,2}.npz` on all 3 seeds; per-seed corr/NLL/CRPS within 1e-9 of the phase-15 cache and of the phase-14 canonical column; the kl=0.1 config is bit-identical to the phase-15 arm config.

| arm | asset | corr | NLL | CRPS | dcorr-lo (this asset, vs rv6_ols) | date | artifact |
|---|---|---|---|---|---|---|---|
| residual_rv6_kl1 | btc | 0.6899 +- 0.0002 | 0.9660 +- 0.0022 | 0.4026 +- 0.0012 | -0.0002 | 2026-10-17 | `results/phase17/predictions/residual_rv6_kl1__btc__seed*.npz` |
| residual_rv6_kl1 | ethusdt | 0.6453 +- 0.0005 | 0.9477 +- 0.0270 | 0.3489 +- 0.0040 | -0.0003 | 2026-10-17 | `results/phase17/predictions/residual_rv6_kl1__ethusdt__seed*.npz` |
| residual_rv6_kl1 | bnbusdt | 0.7817 +- 0.0003 | 0.8379 +- 0.0035 | 0.3259 +- 0.0006 | -0.0003 | 2026-10-17 | `results/phase17/predictions/residual_rv6_kl1__bnbusdt__seed*.npz` |
| residual_rv6_kl1 | dogeusdt | 0.7457 +- 0.0000 | 0.7577 +- 0.0000 | 0.3341 +- 0.0000 | -0.0000 | 2026-10-17 | `results/phase17/predictions/residual_rv6_kl1__dogeusdt__seed*.npz` |

Rule application (frozen rule verbatim; deltas = candidate - reference):

- Pooled dNLL seed-mean +0.0093, 95% CI [+0.0010, +0.0174] -- the CI excludes zero in the INCUMBENT's favor, not the candidate's; gate 1 FAILS.
- Per-asset dcorr CI lower bounds: btc -0.0002, ethusdt -0.0003, bnbusdt -0.0003, dogeusdt -0.0000 -- all above -0.01; gate 2 passes.
- Pooled dcorr seed-mean -0.0001 (95% CI [-0.0004, +0.0001]); pooled dCRPS (descriptive, raw units) seed-mean -0.0002 (95% CI [-0.0024, +0.0018]).

**Verdict: honest negative -- the kl=1.0 hope dies with a CI.** Pooled dNLL seed-mean +0.0093 (95% CI [+0.0010, +0.0174], gate 1 failed), per-asset dcorr-lo btc -0.0002 / ethusdt -0.0003 / bnbusdt -0.0003 / dogeusdt -0.0000 (gate 2 passed). The correlation gate passes only because kl=1.0 collapses the variance head (sigma_cv 0.002-0.020 vs 0.096-0.224 at kl=0.1): the arm ties the OLS on correlation by becoming near-deterministic, and pays for it on NLL where it matters -- per-asset dNLL CIs ethusdt [+0.0043, +0.0382] and dogeusdt [+0.0395, +0.0610] against bnbusdt [-0.0323, -0.0080] and btc [-0.0284, +0.0134]. Point incumbent unchanged: rv6_ols.

Descriptive addendum (NOT gating; kl=1.0 arm, this run, seed means, vs the kl=0.1 rows in results/phase14/summary.json = the phase-15 canonical column): epistemic share btc 0.2074 -> 0.1508, ethusdt 0.2203 -> 0.1456, bnbusdt 0.2477 -> 0.1805, dogeusdt 0.3289 -> 0.2750; sigma_cv btc 0.1682 -> 0.0068, ethusdt 0.2236 -> 0.0148, bnbusdt 0.0959 -> 0.0203, dogeusdt 0.1510 -> 0.0024; coverage 50/80/95 btc 0.527/0.850/0.964 -> 0.502/0.847/0.966, ethusdt 0.604/0.862/0.948 -> 0.609/0.877/0.972, bnbusdt 0.483/0.785/0.930 -> 0.509/0.812/0.942, dogeusdt 0.561/0.852/0.953 -> 0.632/0.903/0.971; climatology delta btc -0.0004 -> -0.0035, ethusdt +0.0368 -> +0.0229, bnbusdt +0.0071 -> -0.0023, dogeusdt +0.0226 -> +0.0298. The kl=1.0 arm improves interval coverage on 3/4 assets, but its sigma carries almost no example-level information (sigma_cv ~ 0), so the uncertainty incumbency (raw_f10) is untouched by this arm.

Run: 2026-10-17, seeds [0, 1, 2], 15 trainings (3 reproduction-gate + 12 candidate), B = 2000 draws, block = 10 anchors, wall 65s, numpy 2.5.3, torch 2.14.1. Artifacts: results/phase17/{challenge.json, verdict.json, predictions/}; script scripts/phase17_kl1_challenge.py.

## Phase 18 -- closed-form conditional variance: RV6 routed around the gradient path (2026-10-17)

Pre-registration (script docstring, written BEFORE the run): the last evidence-ranked attack on the residual arm's variance-head defect -- fit the conditional variance in CLOSED FORM on the model's residuals as a function of the RV6 features (61/183/549/1647/2745/12078-bar trailing log-RV, the residualizer design columns; the residual inputs carry only the f10 RV subset at channels 6..9), sampling-free, mean untouched, no retraining. Candidates (exactly these; fit per (asset, seed) on non-test data, selection on seed-mean VALIDATION NLL, one test read for the winner): V0 no-cal; V1 multiplicative OLS on log z^2 (clamp [-2, 2]); V2 direct log-variance OLS (floor 1e-6, ceil exp(30)); V3 constant val-tail-50 c (phase-11 val_tail50, imported). Reproduction gate: per-example test arrays BITWISE equal to `results/phase15/predictions/residual_rv6__<asset>__seed{0,1,2}.npz` on ALL 4 assets x 3 seeds (the formal gate asset was BTC; the saved npz made the check total), metric guards <= 1e-9 vs the phase-15 cache, config equality with the phase-15 arm, RV6 anchor-alignment guard. Bootstrap = phase-15 functions reused verbatim (block = 10 anchors, B = 2000, master seed 152026); slot 0 for the point-incumbency application (dcorr draws bitwise the phase-15 values, guarded against results/phase15/bootstrap.json), slot 2 for the uncertainty application with the raw-f10 reference paired SEED-MATCHED (candidate seed k vs reference seed k, identical index vector across k).

Winner of validation NLL per asset: BTC V0_no_cal (1.1214 vs V3 1.1216), ethusdt/bnbusdt/dogeusdt V3_val_tail50. **The RV6-conditional forms under test died in validation on EVERY asset: V1 validation seed-mean NLL 2.28-2.54, V2 2.26-2.80, vs V0 0.87-1.14.** Mechanism (measured): the trained near-init net's in-sample train residuals are unrepresentative -- median train z^2 ~ 0.22 with a heavy well-fit tail (min log z^2 ~ -16) -- so the log-space OLS fits "variance far below sigma^2" from in-sample overfit and extrapolates it into a higher-vol out-of-sample regime. The deployed variance is therefore the phase-11 val-tail-50 SCALAR (3/4 assets) or nothing (BTC) -- the recalibration reference to beat, not the conditional form; sigma_cv and Spearman(sigma, |err|) are unchanged by construction.

| arm | asset | corr | NLL | CRPS | dcorr-lo (this asset, vs raw_f10) | date | artifact |
|---|---|---|---|---|---|---|---|
| residual_rv6_cv | btc | 0.6784 +- 0.0105 | 0.9999 +- 0.0201 | 0.4108 +- 0.0081 | +0.3050 | 2026-10-17 | `results/phase18/predictions/residual_rv6_cv__btc__seed*.npz` |
| residual_rv6_cv | ethusdt | 0.6334 +- 0.0039 | 0.9886 +- 0.0077 | 0.3592 +- 0.0020 | +0.3445 | 2026-10-17 | `results/phase18/predictions/residual_rv6_cv__ethusdt__seed*.npz` |
| residual_rv6_cv | bnbusdt | 0.7746 +- 0.0019 | 0.8782 +- 0.0061 | 0.3366 +- 0.0042 | +0.3435 | 2026-10-17 | `results/phase18/predictions/residual_rv6_cv__bnbusdt__seed*.npz` |
| residual_rv6_cv | dogeusdt | 0.7291 +- 0.0043 | 0.7720 +- 0.0332 | 0.3420 +- 0.0086 | +0.4696 | 2026-10-17 | `results/phase18/predictions/residual_rv6_cv__dogeusdt__seed*.npz` |

corr/NLL/CRPS are the candidate's (mean bitwise the phase-15 residual_rv6 rows; per-asset NLL/CRPS seed mean +- std after the winner's calibration -- BTC's row is bitwise the phase-15 residual_rv6 row). dcorr-lo = per-asset delta-corr 95% CI lower bound, candidate vs raw_f10.

Rule applications (frozen rule verbatim; deltas = candidate - reference; BOTH reported):

1. vs raw_f10 (uncertainty incumbent): pooled dNLL seed-mean -0.4129, 95% CI [-0.4615, -0.3704] -- excludes zero in the candidate's favor; gate 1 PASSES. Per-asset dcorr CI lower bounds btc +0.3050, ethusdt +0.3445, bnbusdt +0.3435, dogeusdt +0.4696 -- all above -0.01; gate 2 PASSES. **Per the frozen rule the candidate REPLACES raw_f10 as the uncertainty incumbent.** Pooled dCRPS (normalized units, descriptive) 95% CI [-0.3475, -0.2889].

2. vs rv6_ols (point incumbent): pooled dNLL seed-mean +0.0429, 95% CI [+0.0314, +0.0543] -- in the INCUMBENT's favor; gate 1 FAILS. Per-asset dcorr CI lower bounds btc -0.0168, ethusdt -0.0185, bnbusdt -0.0104, dogeusdt -0.0259 (bitwise the phase-15 residual_rv6-vs-rv6_ols values: the mean is unchanged, only NLL/CRPS moved); gate 2 FAILS. Point incumbent unchanged: rv6_ols.

**Verdict: the rule moves the uncertainty title, but NOT because a conditional variance was found.** The pre-registered mean caveat applies verbatim: the (ii) pass is driven by the residual MEAN -- the phase-15 rows already showed residual NLL < raw f10 NLL on every asset; the frozen rule's NLL+corr gates cannot see that the deployed "uncertainty" is a single validation-tail scalar (3/4 assets) or the untouched near-init head (BTC). Climatology wins move only 3 -> 4 of 12 calibrated cells; the arm still loses to its constant train-variance reference on 8/12 cells; sigma_cv stays in the inert 0.09-0.23 band. Honest headline: **no BNN arm holds both titles on the merits -- one arm now carries both LABELS, its point title still contested (gate-1 loss to RV6 OLS stands) and its uncertainty title won on the mean plus a near-no-op scalar while the variance-head defect survives its last evidence-ranked attack.** The closed-form conditional variance, the untried lever, is now a closed lever too: fit on the model's own train residuals, it cannot even beat a constant on validation.

Run: 2026-10-17, seeds [0, 1, 2], 12 trainings, B = 2000 draws, block = 10 anchors, wall 42s (collect) + 5s (analyze), numpy 2.5.3, torch 2.14.1, python 3.13.16. Artifacts: results/phase18/{conditional_variance.json, verdict.json, predictions/}; script scripts/phase18_conditional_variance.py.

## Phase 20 -- validation-only OLS ladder hillclimb (2026-10-17)

**Point seat reseated: champion-ladder OLS replaces RV6 OLS.** The shared ladder is **30/100/250/400/800/1000/1600/1647/2400/9000/20000 bars**. Pre-registration: `scripts/phase20_ols_hillclimb.py` docstring and `results/phase20/preregistration.json`; exhaustive single ADD/DROP/SWAP moves, train-only OLS, summed four-asset validation Gaussian NLL, improvement threshold > 1e-4, maximum ten accepted steps. The climb hit its ten-step cap (not a certified local optimum), reducing validation objective 4.043737519 -> 3.968916281. Per-asset ladders are descriptive only and never tested. Exactly two frozen test applications followed selection; phase-15 bootstrap kernels, 10-anchor blocks, B=2000, slots 0/2, seed-matched uncertainty reference. Independent asset pooling retains the cross-asset-dependence caveat.

Only the passing point-seat application receives rows (delta CIs = candidate minus RV6 OLS; correlation/NLL/CRPS are full-test point metrics, CRPS in raw-return units):

| arm | asset | corr | NLL | CRPS | delta-corr 95% CI | delta-NLL 95% CI | date | artifact |
|---|---|---|---|---|---|---|---|---|
| champion_ols | btc | 0.710892 | 0.940056 | 0.390867 | [+0.014881, +0.027479] | [-0.043586, -0.021923] | 2026-10-17 | `results/phase20/predictions/champion_ols__btc.npz` |
| champion_ols | ethusdt | 0.660322 | 0.906887 | 0.339656 | [+0.007676, +0.023883] | [-0.029591, -0.010057] | 2026-10-17 | `results/phase20/predictions/champion_ols__ethusdt.npz` |
| champion_ols | bnbusdt | 0.786331 | 0.845550 | 0.329335 | [+0.001789, +0.008074] | [-0.021196, -0.004712] | 2026-10-17 | `results/phase20/predictions/champion_ols__bnbusdt.npz` |
| champion_ols | dogeusdt | 0.748184 | 0.702702 | 0.323890 | [-0.003030, +0.007808] | [-0.011404, +0.002548] | 2026-10-17 | `results/phase20/predictions/champion_ols__dogeusdt.npz` |

Point application: pooled delta-NLL -0.017822, 95% CI **[-0.022627, -0.013491]**; every per-asset delta-corr CI lower bound > -0.01. **Both gates pass.** OLS is deterministic; repeated seed slots are identical copies for the bootstrap API, not independent runs.

Uncertainty application (reported, no leaderboard rows): champion residual recipe, seeds 0/1/2, val-tail-50 scalar c on every asset, versus the actual installed phase-18 arrays (BTC V0_no_cal, other assets V3_val_tail50). Pooled delta-NLL -0.008308, 95% CI **[-0.017544, +0.000804]**; delta-corr CIs BTC [+0.013070, +0.029750], ETH [-0.014835, +0.011795], BNB [+0.003139, +0.011360], DOGE [-0.003437, +0.014503]. **Both gates fail** (NLL includes zero; ETH corr lower bound < -0.01). The uncertainty seat remains phase-18 residual_rv6_cv; no combined-title claim.

Guard limitation, disclosed before the climb: phase-15 NPZs contain test predictions only, so the requested saved-validation reconciliation is unavailable. RV6 validation NLL was instead independently reconstructed from the phase-15 lstsq path and checked against package `fit_rv_ols`: BTC 1.184069445348, ETH 1.169818032908, BNB 0.860577447750, DOGE 0.829272592870; maximum absolute difference **1.11e-16**. This is a reconstructed-path guard, not a saved-validation comparison. Training's automatic test diagnostics used validation placeholders; actual test predictions were restored only after fitting calibration. Full trajectory, descriptive ladders, both applications and calibration fits: `results/phase20/{hillclimb.json,verdict.json,predictions/}`. Suite and repository Ruff checks pass; no package or test changes.

## Phase 21 -- deeper validation-only ladder hillclimb (2026-10-17)

**Both applications pass: the point and uncertainty seats are reseated, by distinct arms sharing the selected ladder.** Champion: **5/30/100/120/150/300/400/500/800/1300/2000/12000/18000/20000/24000 bars**. The OLS point arm is not the residual uncertainty arm; this is not a claim that one arm holds both titles or that the variance-head defect is fixed.

Pre-registration: `scripts/phase21_ladder_hillclimb2.py` docstring and `results/phase21/preregistration.json`. Shared four-asset validation NLL only; train-only OLS; extended 36-horizon pool; exhaustive single ADD/DROP/SWAP, PAIR-ADD and two-for-two PAIR-SWAP. The latter interpretation was explicitly fixed before execution; actual initial neighborhood 17,111, not the approximate 1,100 estimate. Phase-20 saved champion validation objective reproduced **exactly** at 3.9689162814319614; maximum per-asset difference against independent package OLS 4.44e-16. No test arrays opened before selection. The initial shell timed out during validation step 5; the unchanged deterministic selection was replayed without a timeout, before either test application.

**Phase 20 was not locally optimal under the richer move set.** Trajectory (added/dropped horizons, summed validation objective, wall seconds):

| step | added | dropped | before | after | seconds | outcome |
|---|---|---|---|---|---|---|
| 1 | 1300, 18000 | 1600, 1647 | 3.968916281 | 3.887231187 | 25.864 | accepted |
| 2 | 5, 2000 | 1000, 2400 | 3.887231187 | 3.860429017 | 23.925 | accepted |
| 3 | 300, 12000 | 250, 9000 | 3.860429017 | 3.855250361 | 23.874 | accepted |
| 4 | 120, 150 | none | 3.855250361 | 3.853563369 | 23.875 | accepted |
| 5 | 500, 24000 | none | 3.853563369 | 3.852786339 | 34.899 | accepted |
| 6 | 1000 | none | 3.852786339 | 3.852774475 | 41.186 | rejected: improvement 0.000011863 < 0.0001 |

The frozen champion is locally optimal **at the pre-registered >1e-4 acceptance threshold**, not an exact mathematical local minimum. Neighborhood counts: 17,111 for steps 1-4, 20,322 for step 5, 22,611 for step 6. Completed run wall time 234.57s (excluding the interrupted validation-only attempt).

Only passing applications receive rows. Corr/NLL/CRPS are full-test metrics (residual rows mean +- sample std over seeds 0/1/2; CRPS raw-return units). Delta-corr CIs compare point rows against phase-20 champion OLS and residual rows against phase-18 residual_rv6_cv:

| arm | asset | corr | NLL | CRPS | delta-corr 95% CI | date | artifact |
|---|---|---|---|---|---|---|---|
| phase21_champion_ols | btc | 0.734443 | 0.899600 | 0.376186 | [+0.017067, +0.031000] | 2026-10-17 | `results/phase21/predictions/champion_ols__btc.npz` |
| phase21_champion_ols | ethusdt | 0.679732 | 0.882333 | 0.331105 | [+0.012062, +0.028495] | 2026-10-17 | `results/phase21/predictions/champion_ols__ethusdt.npz` |
| phase21_champion_ols | bnbusdt | 0.791498 | 0.832319 | 0.325585 | [+0.002437, +0.008078] | 2026-10-17 | `results/phase21/predictions/champion_ols__bnbusdt.npz` |
| phase21_champion_ols | dogeusdt | 0.755227 | 0.692999 | 0.319890 | [+0.001437, +0.013199] | 2026-10-17 | `results/phase21/predictions/champion_ols__dogeusdt.npz` |
| phase21_champion_residual | btc | 0.728457 +- 0.002102 | 0.929482 +- 0.003165 | 0.379415 +- 0.001347 | [+0.038918, +0.063036] | 2026-10-17 | `results/phase21/predictions/champion_residual__btc__seed*.npz` |
| phase21_champion_residual | ethusdt | 0.647881 +- 0.009277 | 0.968959 +- 0.032553 | 0.350265 +- 0.008180 | [+0.003389, +0.026293] | 2026-10-17 | `results/phase21/predictions/champion_residual__ethusdt__seed*.npz` |
| phase21_champion_residual | bnbusdt | 0.784027 +- 0.001249 | 0.860692 +- 0.010614 | 0.327858 +- 0.004002 | [+0.004790, +0.015021] | 2026-10-17 | `results/phase21/predictions/champion_residual__bnbusdt__seed*.npz` |
| phase21_champion_residual | dogeusdt | 0.732977 +- 0.007934 | 0.759072 +- 0.004964 | 0.339546 +- 0.002956 | [-0.007172, +0.015232] | 2026-10-17 | `results/phase21/predictions/champion_residual__dogeusdt__seed*.npz` |

Exactly two frozen-rule applications, phase-15 bootstrap kernels, 10-anchor blocks, B=2000, slots 0/2:

- **POINT PASS** vs saved phase-20 champion OLS: pooled delta-NLL -0.022507, 95% CI **[-0.027268, -0.017990]**; every per-asset delta-corr lower bound > -0.01. OLS deterministic seed slots are identical copies, not independent fits.
- **UNCERTAINTY PASS** vs saved phase-18 installed residual_rv6_cv arrays (BTC V0_no_cal, ETH/BNB/DOGE V3_val_tail50): pooled delta-NLL -0.030803, 95% CI **[-0.039317, -0.022179]**; every per-asset delta-corr lower bound > -0.01. Challenger: incumbent residual recipe refit on the selected ladder, three seeds, validation-tail-50 c on every asset; no recalibration of the reference. Test diagnostics used validation placeholders until c was fitted.

Independent-asset pooling retains the cross-asset-dependence caveat; these frozen gates do not isolate uncertainty quality from mean improvements. Full trajectory, guards, both applications, calibration fits and arrays: `results/phase21/{hillclimb.json,verdict.json,predictions/}`. Suite: 331 passed; repository Ruff clean. Script-only, no package/test changes, no commit.
