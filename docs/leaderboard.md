# Leaderboard (FROZEN pre-registration)

This file is the project's pre-registered decision record. The rule below was frozen before the first bootstrap intervals were computed (phase 15); later phases append rows and never re-read grid tests into the decision.

## Decision rule (verbatim, frozen)

> A candidate replaces the incumbent iff: the pooled 10-anchor-block bootstrap 95% CI on delta-NLL excludes zero in the candidate's favor AND the delta-corr CI lower bound is above -0.01 on every asset. Incumbents: RV6 OLS for point forecasts; raw f10 for uncertainty claims. Every future phase lands one pre-registered row; no grid test reads.

Mechanics: 10-anchor blocks of consecutive test anchors (10 x 549 one-minute bars ~ 3.8 days), B = 2000 paired resamples, deltas = candidate - reference; the CI is the percentile interval of the per-draw seed-mean delta (per-seed CIs are in results/phase15/bootstrap.json). Pooling concatenates per-asset resampled block indices into one anchor multiset per draw. 'In the candidate's favor' for NLL/CRPS = CI below zero; the correlation gate uses per-asset delta-corr CI lower bounds.

## Leaderboard

Seed-mean +- seed-std over seeds 0/1/2 (deterministic references: single value). NLL in normalized target units, CRPS in raw-return units.

| arm | asset | corr | NLL | CRPS | delta-CIs (as candidate) | date | artifact |
|---|---|---|---|---|---|---|---|
| residual_rv6 | btc | 0.6784 +- 0.0105 | 0.9999 +- 0.0201 | 0.4108 +- 0.0081 | residual_rv6_vs_rv6_ols: dNLL [+0.0358, +0.0593], dcorr-lo (this asset) -0.0168<br>residual_rv6_vs_har3_ols: dNLL [-0.0369, -0.0086], dcorr-lo (this asset) +0.0484 | 2026-10-17 | `results/phase15/predictions/residual_rv6__btc__seed*.npz` |
| raw_f10 | btc | 0.3099 +- 0.0173 | 1.2683 +- 0.0463 | 0.7000 +- 0.0437 | raw_f10_vs_climatology: dNLL [-0.2631, -0.1409], dcorr-lo (this asset) +0.2671 | 2026-10-17 | `results/phase15/predictions/raw_f10__btc__seed*.npz` |
| raw_f6 | btc | 0.4356 +- 0.0240 | 1.1951 +- 0.0195 | 0.5324 +- 0.0079 | raw_f6_vs_rv6_ols: dNLL [+0.3052, +0.3799], dcorr-lo (this asset) -0.2935 | 2026-10-17 | `results/phase15/predictions/raw_f6__btc__seed*.npz` |
| rv6_ols | btc | 0.6900 | 0.9726 | 0.4048 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__btc.npz` |
| har3_ols | btc | 0.6154 | 1.0727 | 0.4427 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__btc.npz` |
| climatology | btc | 0.0000 | 1.5201 | 0.7000 | - | 2026-10-17 | `results/phase15/predictions/climatology__btc.npz` |
| residual_rv6 | ethusdt | 0.6334 +- 0.0039 | 0.9964 +- 0.0119 | 0.3621 +- 0.0019 | residual_rv6_vs_rv6_ols: dNLL [+0.0358, +0.0593], dcorr-lo (this asset) -0.0185<br>residual_rv6_vs_har3_ols: dNLL [-0.0369, -0.0086], dcorr-lo (this asset) +0.0259 | 2026-10-17 | `results/phase15/predictions/residual_rv6__ethusdt__seed*.npz` |
| raw_f10 | ethusdt | 0.2144 +- 0.0111 | 1.5069 +- 0.0858 | 0.7816 +- 0.1178 | raw_f10_vs_climatology: dNLL [-0.2631, -0.1409], dcorr-lo (this asset) +0.1643 | 2026-10-17 | `results/phase15/predictions/raw_f10__ethusdt__seed*.npz` |
| raw_f6 | ethusdt | 0.4223 +- 0.0282 | 1.2682 +- 0.0516 | 0.5244 +- 0.0188 | raw_f6_vs_rv6_ols: dNLL [+0.3052, +0.3799], dcorr-lo (this asset) -0.2763 | 2026-10-17 | `results/phase15/predictions/raw_f6__ethusdt__seed*.npz` |
| rv6_ols | ethusdt | 0.6454 | 0.9259 | 0.3468 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__ethusdt.npz` |
| har3_ols | ethusdt | 0.5915 | 0.9859 | 0.3694 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__ethusdt.npz` |
| climatology | ethusdt | 0.0000 | 1.3074 | 0.5142 | - | 2026-10-17 | `results/phase15/predictions/climatology__ethusdt.npz` |
| residual_rv6 | bnbusdt | 0.7746 +- 0.0019 | 0.8877 +- 0.0062 | 0.3360 +- 0.0046 | residual_rv6_vs_rv6_ols: dNLL [+0.0358, +0.0593], dcorr-lo (this asset) -0.0104<br>residual_rv6_vs_har3_ols: dNLL [-0.0369, -0.0086], dcorr-lo (this asset) +0.0114 | 2026-10-17 | `results/phase15/predictions/residual_rv6__bnbusdt__seed*.npz` |
| raw_f10 | bnbusdt | 0.3802 +- 0.0258 | 1.2348 +- 0.0397 | 0.5436 +- 0.0273 | raw_f10_vs_climatology: dNLL [-0.2631, -0.1409], dcorr-lo (this asset) +0.3445 | 2026-10-17 | `results/phase15/predictions/raw_f10__bnbusdt__seed*.npz` |
| raw_f6 | bnbusdt | 0.4694 +- 0.0148 | 1.2189 +- 0.0564 | 0.4917 +- 0.0250 | raw_f6_vs_rv6_ols: dNLL [+0.3052, +0.3799], dcorr-lo (this asset) -0.3558 | 2026-10-17 | `results/phase15/predictions/raw_f6__bnbusdt__seed*.npz` |
| rv6_ols | bnbusdt | 0.7816 | 0.8582 | 0.3339 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__bnbusdt.npz` |
| har3_ols | bnbusdt | 0.7547 | 0.9179 | 0.3526 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__bnbusdt.npz` |
| climatology | bnbusdt | 0.0000 | 2.0357 | 0.9593 | - | 2026-10-17 | `results/phase15/predictions/climatology__bnbusdt.npz` |
| residual_rv6 | dogeusdt | 0.7291 +- 0.0043 | 0.7744 +- 0.0386 | 0.3426 +- 0.0100 | residual_rv6_vs_rv6_ols: dNLL [+0.0358, +0.0593], dcorr-lo (this asset) -0.0259<br>residual_rv6_vs_har3_ols: dNLL [-0.0369, -0.0086], dcorr-lo (this asset) +0.0121 | 2026-10-17 | `results/phase15/predictions/residual_rv6__dogeusdt__seed*.npz` |
| raw_f10 | dogeusdt | 0.1715 +- 0.0526 | 1.2971 +- 0.0682 | 0.8522 +- 0.0905 | raw_f10_vs_climatology: dNLL [-0.2631, -0.1409], dcorr-lo (this asset) +0.0943 | 2026-10-17 | `results/phase15/predictions/raw_f10__dogeusdt__seed*.npz` |
| raw_f6 | dogeusdt | 0.5189 +- 0.0171 | 1.1649 +- 0.0748 | 0.5185 +- 0.0156 | raw_f6_vs_rv6_ols: dNLL [+0.3052, +0.3799], dcorr-lo (this asset) -0.2778 | 2026-10-17 | `results/phase15/predictions/raw_f6__dogeusdt__seed*.npz` |
| rv6_ols | dogeusdt | 0.7456 | 0.7072 | 0.3251 | - | 2026-10-17 | `results/phase15/predictions/rv6_ols__dogeusdt.npz` |
| har3_ols | dogeusdt | 0.7039 | 0.7671 | 0.3461 | - | 2026-10-17 | `results/phase15/predictions/har3_ols__dogeusdt.npz` |
| climatology | dogeusdt | 0.0000 | 1.1843 | 0.5043 | - | 2026-10-17 | `results/phase15/predictions/climatology__dogeusdt.npz` |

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
