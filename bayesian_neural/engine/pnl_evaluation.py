"""Position-level PnL, variance calibration, PIT, and conformal evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr, stdtr
from scipy.stats import cramervonmises, kstest, spearmanr

_ALLOWED_MODES = frozenset({"kelly", "unit", "fixed", "inverse_vol"})
_QUANTILE_LEVELS = np.arange(0.05, 1.0, 0.05, dtype=np.float64)


def _as_finite_1d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(arr)


def _require_positive_df(df: float | None) -> float | None:
    if df is None:
        return None
    val = float(df)
    if not math.isfinite(val) or val <= 2.0:
        raise ValueError(f"Student-t df must be finite and > 2, got {df!r}")
    return val


@dataclass(frozen=True, slots=True)
class PositionPredictions:
    """Predictive gross/net PnL moments and realized outcomes in flat SoA form."""

    mean_gross: np.ndarray
    aleatoric_variance: np.ndarray
    epistemic_variance: np.ndarray
    total_variance: np.ndarray
    realized_gross: np.ndarray
    round_trip_cost: np.ndarray | float

    def __post_init__(self) -> None:
        mean_gross = _as_finite_1d(self.mean_gross, "mean_gross")
        n = mean_gross.size
        ale = _as_finite_1d(self.aleatoric_variance, "aleatoric_variance")
        epi = _as_finite_1d(self.epistemic_variance, "epistemic_variance")
        tot = _as_finite_1d(self.total_variance, "total_variance")
        realized = _as_finite_1d(self.realized_gross, "realized_gross")

        for name, arr in (
            ("aleatoric_variance", ale),
            ("epistemic_variance", epi),
            ("total_variance", tot),
            ("realized_gross", realized),
        ):
            if arr.size != n:
                raise ValueError(f"{name} length {arr.size} does not match mean_gross length {n}")

        if np.ndim(self.round_trip_cost) == 0:
            cost_val = float(self.round_trip_cost)
            if not math.isfinite(cost_val) or cost_val < 0.0:
                raise ValueError(
                    f"round_trip_cost must be finite and >= 0, got {self.round_trip_cost!r}"
                )
            cost = np.full(n, cost_val, dtype=np.float64)
        else:
            cost = _as_finite_1d(self.round_trip_cost, "round_trip_cost")
            if cost.size != n:
                raise ValueError(
                    f"round_trip_cost length {cost.size} does not match mean_gross length {n}"
                )
            if np.any(cost < 0.0):
                raise ValueError("round_trip_cost must be non-negative")

        if np.any(ale < 0.0):
            raise ValueError("aleatoric_variance must be non-negative")
        if np.any(epi < -1e-12):
            raise ValueError("epistemic_variance must be non-negative")
        if np.any(tot <= 0.0):
            raise ValueError("total_variance must be strictly positive")

        object.__setattr__(self, "mean_gross", mean_gross)
        object.__setattr__(self, "aleatoric_variance", ale)
        object.__setattr__(self, "epistemic_variance", np.maximum(epi, 0.0))
        object.__setattr__(self, "total_variance", tot)
        object.__setattr__(self, "realized_gross", realized)
        object.__setattr__(self, "round_trip_cost", cost)

    @property
    def mean_net(self) -> np.ndarray:
        return self.mean_gross - self.round_trip_cost

    @property
    def realized_net(self) -> np.ndarray:
        return self.realized_gross - self.round_trip_cost

    @property
    def total_std(self) -> np.ndarray:
        return np.sqrt(self.total_variance)


@dataclass(frozen=True, slots=True)
class EvalDecisionPolicy:
    """Decision gating and position sizing policy for PnL evaluation."""

    mode: str = "kelly"
    kelly_fraction: float = 0.25
    max_weight: float = 1.0
    min_expected_net_pnl: float = 0.0
    min_prob_profitable: float = 0.5
    min_snr: float = 0.0
    max_epistemic_share: float = 1.0
    variance_floor: float = 1e-8
    fixed_cost: float = 0.0
    conformal_lower_multiplier: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in _ALLOWED_MODES:
            raise ValueError(f"mode must be one of {sorted(_ALLOWED_MODES)}, got {self.mode!r}")
        for name in (
            "kelly_fraction",
            "max_weight",
            "fixed_cost",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
            object.__setattr__(self, name, val)

        min_exp = float(self.min_expected_net_pnl)
        if not math.isfinite(min_exp):
            raise ValueError("min_expected_net_pnl must be finite")
        object.__setattr__(self, "min_expected_net_pnl", min_exp)

        for name in ("min_prob_profitable", "max_epistemic_share"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
            object.__setattr__(self, name, val)

        min_snr = float(self.min_snr)
        if not math.isfinite(min_snr):
            raise ValueError("min_snr must be finite")
        object.__setattr__(self, "min_snr", min_snr)

        v_floor = float(self.variance_floor)
        if not math.isfinite(v_floor) or v_floor <= 0.0:
            raise ValueError("variance_floor must be finite and > 0")
        object.__setattr__(self, "variance_floor", v_floor)

        if self.conformal_lower_multiplier is not None:
            lcb = float(self.conformal_lower_multiplier)
            if not math.isfinite(lcb) or lcb < 0.0:
                raise ValueError("conformal_lower_multiplier must be finite and >= 0")
            object.__setattr__(self, "conformal_lower_multiplier", lcb)


@dataclass(frozen=True, slots=True)
class PnLEvaluationResult:
    """Complete PnL, calibration, PIT, and conformal evaluation outputs."""

    metrics: dict[str, Any]
    weights: np.ndarray
    net_returns: np.ndarray
    prob_profitable: np.ndarray
    pit: np.ndarray
    effective_prob_profitable: np.ndarray | None = None


def probability_profitable(
    mean_net: np.ndarray | float,
    total_std: np.ndarray | float,
    *,
    df: float | None = None,
) -> np.ndarray | float:
    """Compute P(realized_net > 0) under Gaussian or variance-matched Student-t."""
    df_val = _require_positive_df(df)
    scalar = np.ndim(mean_net) == 0 and np.ndim(total_std) == 0
    mu = np.asarray(mean_net, dtype=np.float64)
    std = np.asarray(total_std, dtype=np.float64)
    if not (np.isfinite(mu).all() and np.isfinite(std).all()):
        raise ValueError("mean_net and total_std must be finite")
    if np.any(std < 0.0):
        raise ValueError("total_std must be non-negative")

    mu_b, std_b = np.broadcast_arrays(mu, std)
    out = np.empty_like(mu_b, dtype=np.float64)
    pos = std_b > 0.0
    if np.any(pos):
        if df_val is None:
            out[pos] = ndtr(mu_b[pos] / std_b[pos])
        else:
            scale = std_b[pos] * math.sqrt((df_val - 2.0) / df_val)
            out[pos] = stdtr(df_val, mu_b[pos] / scale)
    if np.any(~pos):
        zero_mu = mu_b[~pos]
        out[~pos] = np.where(zero_mu > 0.0, 1.0, 0.0)
    return float(out) if scalar else np.ascontiguousarray(out)


def decide_weights(
    preds: PositionPredictions,
    policy: EvalDecisionPolicy,
    *,
    df: float | None = None,
) -> np.ndarray:
    """Apply abstention gates and position sizing rule to predictions."""
    mean_net = preds.mean_net
    total_std = preds.total_std
    prob_prof = np.asarray(probability_profitable(mean_net, total_std, df=df), dtype=np.float64)
    epistemic_share = preds.epistemic_variance / preds.total_variance
    snr = mean_net / np.maximum(total_std, math.sqrt(policy.variance_floor))

    active = (
        (mean_net > policy.min_expected_net_pnl)
        & (prob_prof >= policy.min_prob_profitable)
        & (snr >= policy.min_snr)
        & (epistemic_share <= policy.max_epistemic_share)
    )
    if policy.conformal_lower_multiplier is not None:
        lcb = mean_net - policy.conformal_lower_multiplier * total_std
        active = active & (lcb > policy.min_expected_net_pnl)

    if policy.mode == "kelly":
        raw_weights = (
            policy.kelly_fraction
            * mean_net
            / np.maximum(preds.total_variance, policy.variance_floor)
        )
    elif policy.mode in ("unit", "fixed"):
        raw_weights = np.full_like(mean_net, policy.max_weight)
    elif policy.mode == "inverse_vol":
        raw_weights = (
            policy.kelly_fraction
            * mean_net
            / np.maximum(total_std, math.sqrt(policy.variance_floor))
        )
    else:
        raise ValueError(f"unsupported decision policy mode {policy.mode!r}")

    weights = np.where(active, np.clip(raw_weights, 0.0, policy.max_weight), 0.0)
    if policy.fixed_cost > 0.0:
        effective_mean = weights * mean_net - policy.fixed_cost
        effective_std = weights * total_std
        effective_prob = np.asarray(
            probability_profitable(effective_mean, effective_std, df=df),
            dtype=np.float64,
        )
        active_after_cost = (
            (weights > 0.0)
            & (weights * mean_net > policy.fixed_cost)
            & (effective_prob >= policy.min_prob_profitable)
        )
        weights = np.where(active_after_cost, weights, 0.0)
    return np.ascontiguousarray(weights, dtype=np.float64)


def _is_constant(arr: np.ndarray) -> bool:
    span = float(np.ptp(arr))
    scale = max(1.0, float(np.max(np.abs(arr))))
    return span <= 1e-14 * scale


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or _is_constant(x) or _is_constant(y):
        return 0.0
    stat = spearmanr(x, y)[0]
    return float(np.nan_to_num(stat, nan=0.0))


def _mincer_zarnowitz(
    pred_var: np.ndarray,
    err_sq: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """OLS fit of e^2 = intercept + slope * v; returns NaN slope/r2 when Var(v) == 0."""
    n = pred_var.size
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            raise ValueError("weights sum must be positive")
        w = weights / w_sum

    mean_v = float(np.sum(w * pred_var))
    mean_e_sq = float(np.sum(w * err_sq))
    dv = pred_var - mean_v
    de = err_sq - mean_e_sq
    var_v = float(np.sum(w * dv * dv))

    if n < 2 or _is_constant(pred_var) or var_v <= 0.0:
        return {
            "intercept": mean_e_sq,
            "slope": float("nan"),
            "r2": float("nan"),
            "mean_e_sq": mean_e_sq,
            "mean_v": mean_v,
            "var_v": var_v,
        }

    cov = float(np.sum(w * dv * de))
    slope = cov / var_v
    intercept = mean_e_sq - slope * mean_v
    ss_tot = float(np.sum(w * de * de))
    if ss_tot > 0.0 and not _is_constant(err_sq):
        resid = err_sq - (intercept + slope * pred_var)
        ss_res = float(np.sum(w * resid * resid))
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = 0.0
    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "r2": float(r2),
        "mean_e_sq": mean_e_sq,
        "mean_v": mean_v,
        "var_v": var_v,
    }


def _compute_ence_from_sorted(
    var_sorted: np.ndarray,
    err_sq_sorted: np.ndarray,
    n_bins: int,
) -> float:
    n = var_sorted.size
    ence_accum = 0.0
    for group in np.array_split(np.arange(n), min(n_bins, n)):
        if group.size:
            rmv = float(math.sqrt(max(float(np.mean(var_sorted[group])), 0.0)))
            rmse = float(math.sqrt(max(float(np.mean(err_sq_sorted[group])), 0.0)))
            ence_accum += (group.size / n) * abs(rmv - rmse) / max(rmv, 1e-24)
    return float(ence_accum)


def _compute_ence(pred_var: np.ndarray, err_sq: np.ndarray, n_bins: int) -> float:
    order = np.argsort(pred_var, kind="stable")
    return _compute_ence_from_sorted(pred_var[order], err_sq[order], n_bins)


def _joint_mz_regression(
    aleatoric: np.ndarray,
    epistemic: np.ndarray,
    err_sq: np.ndarray,
) -> dict[str, float]:
    """Joint OLS fit e^2 = a + b_A * A + b_E * E."""
    n = err_sq.size
    mean_a = float(np.mean(aleatoric))
    mean_e = float(np.mean(epistemic))
    mean_y = float(np.mean(err_sq))

    if n < 3 or _is_constant(aleatoric) or _is_constant(epistemic):
        return {"a": mean_y, "b_A": float("nan"), "b_E": float("nan"), "r2": float("nan")}

    da = aleatoric - mean_a
    de = epistemic - mean_e
    dy = err_sq - mean_y

    var_a = float(np.mean(da * da))
    var_e = float(np.mean(de * de))
    cov_ae = float(np.mean(da * de))
    det = var_a * var_e - cov_ae * cov_ae

    if var_a <= 0.0 or var_e <= 0.0 or det <= 1e-12 * var_a * var_e:
        return {"a": mean_y, "b_A": float("nan"), "b_E": float("nan"), "r2": float("nan")}

    cov_ay = float(np.mean(da * dy))
    cov_ey = float(np.mean(de * dy))
    b_a = (var_e * cov_ay - cov_ae * cov_ey) / det
    b_e = (var_a * cov_ey - cov_ae * cov_ay) / det
    a = mean_y - b_a * mean_a - b_e * mean_e

    ss_tot = float(np.sum(dy * dy))
    if ss_tot > 0.0 and not _is_constant(err_sq):
        resid = err_sq - (a + b_a * aleatoric + b_e * epistemic)
        ss_res = float(np.sum(resid * resid))
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = 0.0
    return {"a": float(a), "b_A": float(b_a), "b_E": float(b_e), "r2": float(r2)}


def mz_variance_attribution(
    target: Any,
    pred_mean: Any,
    pred_var: Any,
    *,
    aleatoric: Any | None = None,
    epistemic: Any | None = None,
    n_bins: int = 10,
    block_size: int | None = None,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Decompose Mincer-Zarnowitz variance calibration into components, trims, bins, and block CIs."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or int(n_bootstrap) < 0
    ):
        raise ValueError(f"n_bootstrap must be a non-negative integer, got {n_bootstrap!r}")
    if block_size is not None and (
        isinstance(block_size, bool)
        or not isinstance(block_size, (int, np.integer))
        or int(block_size) < 1
    ):
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")

    y = _as_finite_1d(target, "target")
    mu = _as_finite_1d(pred_mean, "pred_mean")
    v = _as_finite_1d(pred_var, "pred_var")
    n = y.size
    if mu.size != n or v.size != n:
        raise ValueError("target, pred_mean, and pred_var must have equal lengths")
    if np.any(v < 0.0):
        raise ValueError("pred_var must be non-negative")

    ale: np.ndarray | None = None
    if aleatoric is not None:
        ale = _as_finite_1d(aleatoric, "aleatoric")
        if ale.size != n:
            raise ValueError("aleatoric length does not match target length")
        if np.any(ale < 0.0):
            raise ValueError("aleatoric must be non-negative")

    epi: np.ndarray | None = None
    if epistemic is not None:
        epi_raw = _as_finite_1d(epistemic, "epistemic")
        if epi_raw.size != n:
            raise ValueError("epistemic length does not match target length")
        if np.any(epi_raw < -1e-12):
            raise ValueError("epistemic must be non-negative")
        epi = np.maximum(epi_raw, 0.0)

    e = y - mu
    e_sq = e * e

    mz_full = _mincer_zarnowitz(v, e_sq)
    mz_aleatoric = _mincer_zarnowitz(ale, e_sq) if ale is not None else None
    mz_epistemic = _mincer_zarnowitz(epi, e_sq) if epi is not None else None
    mz_joint = (
        _joint_mz_regression(ale, epi, e_sq) if (ale is not None and epi is not None) else None
    )

    order = np.argsort(v, kind="stable")
    trim_results: dict[str, dict[str, Any]] = {}
    for key, frac in (("trim_0p1", 0.001), ("trim_1p0", 0.01), ("trim_5p0", 0.05)):
        n_drop = min(int(math.floor(frac * n)), max(n - 1, 0))
        keep_idx = order[: n - n_drop] if n_drop > 0 else order
        mz_trim = _mincer_zarnowitz(v[keep_idx], e_sq[keep_idx])
        trim_results[key] = {
            **mz_trim,
            "n_kept": int(keep_idx.size),
            "n_dropped": int(n_drop),
        }

    k_eff = min(int(n_bins), n)
    groups = [g for g in np.array_split(order, k_eff) if g.size > 0]
    bins_info: list[dict[str, float | int]] = []
    mean_v_all = float(np.mean(v))
    mean_e_sq_all = float(np.mean(e_sq))
    cov_total = float(np.mean((v - mean_v_all) * (e_sq - mean_e_sq_all)))
    var_total = float(np.mean((v - mean_v_all) ** 2))
    cov_within = 0.0
    var_within = 0.0
    ence_accum = 0.0

    for g in groups:
        p_k = g.size / n
        vg = v[g]
        eg = e_sq[g]
        mv_k = float(np.mean(vg))
        me_k = float(np.mean(eg))
        cov_within += p_k * float(np.mean((vg - mv_k) * (eg - me_k)))
        var_within += p_k * float(np.mean((vg - mv_k) ** 2))
        rmv_k = float(math.sqrt(max(mv_k, 0.0)))
        rmse_k = float(math.sqrt(max(me_k, 0.0)))
        ence_accum += p_k * abs(rmv_k - rmse_k) / max(rmv_k, 1e-24)
        bins_info.append(
            {
                "count": int(g.size),
                "mean_v": mv_k,
                "mean_e_sq": me_k,
                "rmv": rmv_k,
                "rmse": rmse_k,
            }
        )

    weights_b = np.array([b["count"] / n for b in bins_info], dtype=np.float64)
    bin_mean_v = np.array([b["mean_v"] for b in bins_info], dtype=np.float64)
    bin_mean_e_sq = np.array([b["mean_e_sq"] for b in bins_info], dtype=np.float64)
    cov_between = float(
        np.sum(weights_b * (bin_mean_v - mean_v_all) * (bin_mean_e_sq - mean_e_sq_all))
    )
    var_between = float(np.sum(weights_b * (bin_mean_v - mean_v_all) ** 2))
    mz_between_bins = _mincer_zarnowitz(bin_mean_v, bin_mean_e_sq, weights=weights_b)

    eff_block = (
        max(1, int(round(n ** (1.0 / 3.0)))) if block_size is None else min(int(block_size), n)
    )
    eff_block = min(eff_block, n)
    n_boot = int(n_bootstrap)

    def _ci95_bounds(samples: np.ndarray) -> tuple[float, float]:
        finite = samples[np.isfinite(samples)]
        if finite.size == 0:
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(finite, [2.5, 97.5])
        return (float(lo), float(hi))

    if n_boot == 0:
        ci95 = {
            "mz_slope": (float("nan"), float("nan")),
            "mz_intercept": (float("nan"), float("nan")),
            "ence": (float("nan"), float("nan")),
        }
    else:
        rng = np.random.default_rng(seed)
        n_blocks = int(math.ceil(n / eff_block))
        offsets = np.arange(eff_block, dtype=np.int64)[None, :]
        boot_slopes = np.empty(n_boot, dtype=np.float64)
        boot_intercepts = np.empty(n_boot, dtype=np.float64)
        boot_ences = np.empty(n_boot, dtype=np.float64)
        for b_idx in range(n_boot):
            starts = rng.integers(0, n, size=n_blocks)[:, None]
            idx = ((starts + offsets).reshape(-1)[:n]) % n
            v_b = v[idx]
            e_sq_b = e_sq[idx]
            mz_b = _mincer_zarnowitz(v_b, e_sq_b)
            boot_slopes[b_idx] = mz_b["slope"]
            boot_intercepts[b_idx] = mz_b["intercept"]
            boot_ences[b_idx] = _compute_ence(v_b, e_sq_b, k_eff)
        ci95 = {
            "mz_slope": _ci95_bounds(boot_slopes),
            "mz_intercept": _ci95_bounds(boot_intercepts),
            "ence": _ci95_bounds(boot_ences),
        }

    return {
        "n": int(n),
        "n_bins": int(k_eff),
        "block_size": int(eff_block),
        "n_bootstrap": n_boot,
        "seed": int(seed),
        "mz_full": mz_full,
        "mz_aleatoric": mz_aleatoric,
        "mz_epistemic": mz_epistemic,
        "mz_joint": mz_joint,
        **trim_results,
        "cov_total": cov_total,
        "var_total": var_total,
        "cov_between": cov_between,
        "cov_within": float(cov_within),
        "var_between": var_between,
        "var_within": float(var_within),
        "mz_between_bins": mz_between_bins,
        "ence": float(ence_accum),
        "bins": bins_info,
        "ci95": ci95,
    }


def evaluate_variance_calibration(
    mean_net: np.ndarray,
    total_variance: np.ndarray,
    realized_net: np.ndarray,
    *,
    aleatoric_variance: np.ndarray | None = None,
    epistemic_variance: np.ndarray | None = None,
    bins: int = 10,
) -> dict[str, float | None]:
    """Evaluate dispersion, QLIKE, Mincer-Zarnowitz, ENCE, and Spearman rank.

    Note: ``homoscedastic_oracle_delta_nll`` (also emitted as
    ``homoscedastic_delta_nll`` for backwards compatibility) compares against an
    oracle homoscedastic baseline fitted to the evaluation split's realized MSE,
    not a train-fitted baseline.
    """
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or int(bins) < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    mu = _as_finite_1d(mean_net, "mean_net")
    var = _as_finite_1d(total_variance, "total_variance")
    y = _as_finite_1d(realized_net, "realized_net")
    if var.size != mu.size or y.size != mu.size:
        raise ValueError("mean_net, total_variance, and realized_net must have equal lengths")
    if np.any(var <= 0.0):
        raise ValueError("total_variance must be strictly positive")

    err = y - mu
    err_sq = err * err
    abs_err = np.abs(err)
    std = np.sqrt(var)

    dispersion_ratio = float(np.mean(err_sq / var))
    qlike_proxy = float(np.mean(np.log(var) + err_sq / var))

    # Oracle comparator: uses the evaluation split's realized MSE (not a train-fitted baseline).
    homo_var = max(float(np.mean(err_sq)), 1e-24)
    nll_hetero = 0.5 * float(np.mean(math.log(2.0 * math.pi) + np.log(var) + err_sq / var))
    nll_homo = 0.5 * float(
        math.log(2.0 * math.pi) + math.log(homo_var) + np.mean(err_sq) / homo_var
    )
    homoscedastic_oracle_delta_nll = nll_hetero - nll_homo

    # Mincer-Zarnowitz regression: e^2 = intercept + slope * total_variance
    mz = _mincer_zarnowitz(var, err_sq)
    mz_intercept = mz["intercept"]
    mz_slope: float | None = None if math.isnan(mz["slope"]) else mz["slope"]
    mz_r2: float | None = None if math.isnan(mz["r2"]) else mz["r2"]

    # Expected Normalized Calibration Error (ENCE) over quantile bins of predicted variance/std.
    order = np.argsort(std, kind="stable")
    ence_accum = 0.0
    n = mu.size
    for group in np.array_split(order, min(int(bins), n)):
        if group.size:
            rmv = float(np.sqrt(np.mean(var[group])))
            rmse = float(np.sqrt(np.mean(err_sq[group])))
            ence_accum += (group.size / n) * abs(rmv - rmse) / max(rmv, 1e-24)

    spearman_total = _safe_spearman(var, abs_err)
    spearman_aleatoric: float | None = None
    if aleatoric_variance is not None:
        ale = _as_finite_1d(aleatoric_variance, "aleatoric_variance")
        if ale.size != n:
            raise ValueError("aleatoric_variance length mismatch")
        spearman_aleatoric = _safe_spearman(ale, abs_err)

    spearman_epistemic: float | None = None
    if epistemic_variance is not None:
        epi = _as_finite_1d(epistemic_variance, "epistemic_variance")
        if epi.size != n:
            raise ValueError("epistemic_variance length mismatch")
        spearman_epistemic = _safe_spearman(epi, abs_err)

    return {
        "dispersion_ratio": dispersion_ratio,
        "qlike_proxy": qlike_proxy,
        "homoscedastic_oracle_delta_nll": homoscedastic_oracle_delta_nll,
        "homoscedastic_delta_nll": homoscedastic_oracle_delta_nll,
        "mz_intercept": float(mz_intercept),
        "mz_slope": mz_slope,
        "mz_r2": mz_r2,
        "ence": float(ence_accum),
        "spearman_total": spearman_total,
        "spearman_aleatoric": spearman_aleatoric,
        "spearman_epistemic": spearman_epistemic,
    }


def _compute_pit_array(
    mean_net: np.ndarray,
    total_std: np.ndarray,
    realized_net: np.ndarray,
    *,
    df: float | None = None,
) -> np.ndarray:
    df_val = _require_positive_df(df)
    mu = _as_finite_1d(mean_net, "mean_net")
    std = _as_finite_1d(total_std, "total_std")
    y = _as_finite_1d(realized_net, "realized_net")
    if std.size != mu.size or y.size != mu.size:
        raise ValueError("mean_net, total_std, and realized_net must have equal lengths")
    if np.any(std <= 0.0):
        raise ValueError("total_std must be strictly positive")

    z = (y - mu) / std
    if df_val is None:
        return np.ascontiguousarray(ndtr(z), dtype=np.float64)
    scale_factor = math.sqrt((df_val - 2.0) / df_val)
    return np.ascontiguousarray(stdtr(df_val, z / scale_factor), dtype=np.float64)


def evaluate_pit(
    mean_net: np.ndarray,
    total_std: np.ndarray,
    realized_net: np.ndarray,
    *,
    df: float | None = None,
    bins: int = 10,
) -> dict[str, Any]:
    """Evaluate Probability Integral Transform uniformity and tail calibration."""
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or int(bins) < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    pit = _compute_pit_array(mean_net, total_std, realized_net, df=df)
    ks_res = kstest(pit, "uniform")
    cvm_res = cramervonmises(pit, "uniform")
    empirical_cdf = np.mean(pit[None, :] <= _QUANTILE_LEVELS[:, None], axis=1)
    q_rmse = float(np.sqrt(np.mean((empirical_cdf - _QUANTILE_LEVELS) ** 2)))
    counts, _ = np.histogram(pit, bins=int(bins), range=(0.0, 1.0))

    return {
        "pit_mean": float(np.mean(pit)),
        "pit_variance": float(np.var(pit)),
        "pit_ks_stat": float(ks_res.statistic),
        "pit_ks_pvalue": float(ks_res.pvalue),
        "pit_cvm_stat": float(cvm_res.statistic),
        "pit_left_tail_05": float(np.mean(pit <= 0.05)),
        "pit_right_tail_95": float(np.mean(pit >= 0.95)),
        "quantile_calibration_rmse": q_rmse,
        "pit_histogram": [int(c) for c in counts],
    }


def _winkler_score(
    lower: np.ndarray,
    upper: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> float:
    width = upper - lower
    penalty_low = np.where(y < lower, (2.0 / alpha) * (lower - y), 0.0)
    penalty_high = np.where(y > upper, (2.0 / alpha) * (y - upper), 0.0)
    return float(np.mean(width + penalty_low + penalty_high))


def evaluate_conformal_pnl_intervals(
    preds: PositionPredictions,
    cal_preds: PositionPredictions,
    *,
    levels: Iterable[float] = (0.5, 0.8, 0.9, 0.95),
    active_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate symmetric, asymmetric, and one-sided Conformal VaR/LCB intervals."""
    cal_z = (cal_preds.realized_net - cal_preds.mean_net) / cal_preds.total_std
    n_cal = cal_z.size
    abs_sorted = np.sort(np.abs(cal_z))
    lower_sorted = np.sort(-cal_z)
    upper_sorted = np.sort(cal_z)

    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool)
        if mask.ndim != 1 or mask.size != preds.mean_net.size:
            raise ValueError("active_mask must be 1-D with same length as preds")
    else:
        mask = np.ones(preds.mean_net.size, dtype=bool)

    active_count = int(np.sum(mask))
    test_mu = preds.mean_net[mask]
    test_std = preds.total_std[mask]
    test_y = preds.realized_net[mask]

    level_results: dict[float, dict[str, Any]] = {}
    flat_metrics: dict[str, Any] = {
        "cal_count": int(n_cal),
        "active_count": active_count,
    }

    for raw_level in levels:
        level = float(raw_level)
        if not math.isfinite(level) or not 0.0 < level < 1.0:
            raise ValueError(f"levels must be finite and in (0, 1), got {raw_level!r}")
        alpha = 1.0 - level

        rank_sym = int(math.ceil((n_cal + 1) * level))
        if rank_sym > n_cal:
            raise ValueError(f"level {level!r} requires rank {rank_sym} > cal_count={n_cal}")
        q_sym = float(abs_sorted[rank_sym - 1])
        q_lcb = float(lower_sorted[rank_sym - 1])

        rank_tail = int(math.ceil((n_cal + 1) * (1.0 - 0.5 * alpha)))
        if rank_tail <= n_cal:
            q_asym_lo: float | None = float(lower_sorted[rank_tail - 1])
            q_asym_hi: float | None = float(upper_sorted[rank_tail - 1])
        else:
            q_asym_lo = None
            q_asym_hi = None

        pct_float = 100.0 * level
        pct_tag = (
            str(int(round(pct_float))) if abs(pct_float - round(pct_float)) < 1e-6 else f"{level:g}"
        )

        if active_count == 0:
            entry: dict[str, Any] = {
                "nominal_coverage": level,
                "alpha": alpha,
                "sym_multiplier": q_sym,
                "sym_coverage": None,
                "sym_coverage_error": None,
                "sym_mean_width": None,
                "sym_winkler_score": None,
                "asym_lower_multiplier": q_asym_lo,
                "asym_upper_multiplier": q_asym_hi,
                "asym_coverage": None,
                "asym_coverage_error": None,
                "asym_mean_width": None,
                "asym_winkler_score": None,
                "lcb_multiplier": q_lcb,
                "lcb_miss_rate": None,
                "lcb_miss_rate_error": None,
                "mean_conformal_var": None,
            }
        else:
            sym_lo = test_mu - q_sym * test_std
            sym_hi = test_mu + q_sym * test_std
            sym_cov = float(np.mean((test_y >= sym_lo) & (test_y <= sym_hi)))
            sym_width = float(np.mean(sym_hi - sym_lo))
            sym_winkler = _winkler_score(sym_lo, sym_hi, test_y, alpha)

            if q_asym_lo is not None and q_asym_hi is not None:
                asym_lo = test_mu - q_asym_lo * test_std
                asym_hi = test_mu + q_asym_hi * test_std
                cov_val = float(np.mean((test_y >= asym_lo) & (test_y <= asym_hi)))
                asym_cov: float | None = cov_val
                asym_cov_err: float | None = cov_val - level
                asym_width: float | None = float(np.mean(asym_hi - asym_lo))
                asym_winkler: float | None = _winkler_score(asym_lo, asym_hi, test_y, alpha)
            else:
                asym_cov = None
                asym_cov_err = None
                asym_width = None
                asym_winkler = None

            lcb = test_mu - q_lcb * test_std
            lcb_miss = float(np.mean(test_y < lcb))
            mean_var = float(np.mean(-lcb))

            entry = {
                "nominal_coverage": level,
                "alpha": alpha,
                "sym_multiplier": q_sym,
                "sym_coverage": sym_cov,
                "sym_coverage_error": sym_cov - level,
                "sym_mean_width": sym_width,
                "sym_winkler_score": sym_winkler,
                "asym_lower_multiplier": q_asym_lo,
                "asym_upper_multiplier": q_asym_hi,
                "asym_coverage": asym_cov,
                "asym_coverage_error": asym_cov_err,
                "asym_mean_width": asym_width,
                "asym_winkler_score": asym_winkler,
                "lcb_multiplier": q_lcb,
                "lcb_miss_rate": lcb_miss,
                "lcb_miss_rate_error": lcb_miss - alpha,
                "mean_conformal_var": mean_var,
            }

        level_results[level] = entry
        flat_metrics[f"sym_coverage_{pct_tag}"] = entry["sym_coverage"]
        flat_metrics[f"sym_mean_width_{pct_tag}"] = entry["sym_mean_width"]
        flat_metrics[f"sym_winkler_score_{pct_tag}"] = entry["sym_winkler_score"]
        flat_metrics[f"asym_coverage_{pct_tag}"] = entry["asym_coverage"]
        flat_metrics[f"asym_mean_width_{pct_tag}"] = entry["asym_mean_width"]
        flat_metrics[f"asym_winkler_score_{pct_tag}"] = entry["asym_winkler_score"]
        flat_metrics[f"lcb_miss_rate_{pct_tag}"] = entry["lcb_miss_rate"]
        flat_metrics[f"mean_conformal_var_{pct_tag}"] = entry["mean_conformal_var"]

    flat_metrics["levels"] = level_results
    return flat_metrics


def _binary_calibration_ece(
    probability: np.ndarray,
    event: np.ndarray,
    bins: int = 10,
) -> float:
    order = np.argsort(probability, kind="stable")
    n = order.size
    error = 0.0
    for group in np.array_split(order, min(bins, n)):
        if group.size:
            error += (group.size / n) * abs(
                float(np.mean(probability[group])) - float(np.mean(event[group]))
            )
    return float(error)


def evaluate_position_forecaster(
    preds: PositionPredictions,
    *,
    policy: EvalDecisionPolicy = EvalDecisionPolicy(),
    periods_per_year: float,
    cal_preds: PositionPredictions | None = None,
    df: float | None = None,
    levels: Iterable[float] = (0.5, 0.8, 0.9, 0.95),
) -> PnLEvaluationResult:
    """Evaluate trading PnL, risk-adjusted ratios, calibration, PIT, and conformal intervals."""
    ppy = float(periods_per_year)
    if not math.isfinite(ppy) or ppy <= 0.0:
        raise ValueError(f"periods_per_year must be positive and finite, got {periods_per_year!r}")

    prob_prof = np.asarray(
        probability_profitable(preds.mean_net, preds.total_std, df=df),
        dtype=np.float64,
    )
    weights = decide_weights(preds, policy, df=df)
    active = weights > 0.0
    if policy.fixed_cost > 0.0:
        effective_prob_prof = np.where(
            active,
            np.asarray(
                probability_profitable(
                    weights * preds.mean_net - policy.fixed_cost,
                    weights * preds.total_std,
                    df=df,
                ),
                dtype=np.float64,
            ),
            0.0,
        )
    else:
        effective_prob_prof = prob_prof

    gross_returns = weights * preds.realized_gross
    fee_drag = weights * preds.round_trip_cost + np.where(active, policy.fixed_cost, 0.0)
    net_returns = gross_returns - fee_drag

    mean_gross_pnl = float(np.mean(gross_returns))
    mean_fee_drag = float(np.mean(fee_drag))
    mean_net_pnl = float(np.mean(net_returns))

    std_net = float(np.std(net_returns, ddof=1)) if net_returns.size > 1 else 0.0
    sharpe_step = (mean_net_pnl / std_net) if std_net > 1e-12 else 0.0
    sharpe_annualized = sharpe_step * math.sqrt(ppy)

    downside = np.minimum(net_returns, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside * downside)))
    if downside_dev > 1e-12:
        sortino_annualized = (mean_net_pnl / downside_dev) * math.sqrt(ppy)
    else:
        sortino_annualized = float("inf") if mean_net_pnl > 0.0 else 0.0

    gross_wins = float(np.sum(np.maximum(net_returns, 0.0)))
    gross_losses = float(-np.sum(np.minimum(net_returns, 0.0)))
    if gross_losses > 1e-15:
        profit_factor = gross_wins / gross_losses
    else:
        profit_factor = float("inf") if gross_wins > 0.0 else 0.0

    wealth_factors = 1.0 + net_returns
    ruin = bool(np.any(wealth_factors <= 0.0))
    equity = np.empty(net_returns.size + 1, dtype=np.float64)
    equity[0] = 1.0
    equity[1:] = np.cumprod(np.maximum(wealth_factors, 0.0))
    peaks = np.maximum.accumulate(equity)
    drawdowns = np.where(peaks > 0.0, (peaks - equity) / peaks, 0.0)
    max_drawdown = float(np.max(drawdowns))

    kelly_realized_growth = float("-inf") if ruin else float(np.mean(np.log1p(net_returns)))
    kelly_predicted_growth = float(
        np.mean(
            weights * preds.mean_net
            - np.where(active, policy.fixed_cost, 0.0)
            - 0.5 * (weights * weights) * preds.total_variance
        )
    )

    y_prof = (preds.realized_net > 0.0).astype(np.float64)
    brier = float(np.mean((prob_prof - y_prof) ** 2))
    p_bar = float(np.mean(y_prof))
    brier_ref = p_bar * (1.0 - p_bar)
    bss: float | None = float(1.0 - brier / brier_ref) if brier_ref > 1e-12 else None
    ece = _binary_calibration_ece(prob_prof, y_prof)

    var_cal = evaluate_variance_calibration(
        preds.mean_net,
        preds.total_variance,
        preds.realized_net,
        aleatoric_variance=preds.aleatoric_variance,
        epistemic_variance=preds.epistemic_variance,
    )
    pit_arr = _compute_pit_array(preds.mean_net, preds.total_std, preds.realized_net, df=df)
    pit_metrics = evaluate_pit(preds.mean_net, preds.total_std, preds.realized_net, df=df)

    metrics: dict[str, Any] = {
        "sample_count": int(net_returns.size),
        "active_trade_count": int(np.sum(active)),
        "abstention_rate": float(1.0 - np.mean(active)),
        "mean_weight": float(np.mean(weights)),
        "mean_gross_pnl": mean_gross_pnl,
        "mean_fee_drag": mean_fee_drag,
        "mean_net_pnl": mean_net_pnl,
        "sharpe_step": float(sharpe_step),
        "sharpe_annualized": float(sharpe_annualized),
        "sortino_annualized": float(sortino_annualized),
        "profit_factor": float(profit_factor),
        "max_drawdown": max_drawdown,
        "ruin": ruin,
        "kelly_realized_growth": kelly_realized_growth,
        "kelly_predicted_growth": kelly_predicted_growth,
        "prob_profitable_brier": brier,
        "prob_profitable_bss": bss,
        "prob_profitable_ece": ece,
        **var_cal,
        **pit_metrics,
    }
    if cal_preds is not None:
        metrics["conformal"] = evaluate_conformal_pnl_intervals(preds, cal_preds, levels=levels)
        if np.any(active):
            metrics["conformal_active"] = evaluate_conformal_pnl_intervals(
                preds, cal_preds, levels=levels, active_mask=active
            )

    return PnLEvaluationResult(
        metrics=metrics,
        weights=np.ascontiguousarray(weights),
        net_returns=np.ascontiguousarray(net_returns),
        prob_profitable=np.ascontiguousarray(prob_prof),
        pit=pit_arr,
        effective_prob_profitable=np.ascontiguousarray(effective_prob_prof),
    )


__all__ = [
    "EvalDecisionPolicy",
    "PnLEvaluationResult",
    "PositionPredictions",
    "decide_weights",
    "evaluate_conformal_pnl_intervals",
    "evaluate_pit",
    "evaluate_position_forecaster",
    "evaluate_variance_calibration",
    "mz_variance_attribution",
    "probability_profitable",
]
