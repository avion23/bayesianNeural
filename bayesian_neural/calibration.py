"""Post-hoc, sampling-free calibration of Gaussian (mu, sigma) predictions.

Package module extracting the two calibration primitives that phase 11
(``scripts/phase11_calibration.py``, artifacts in ``results/phase11/``)
validated on 48 frozen-model runs (4 assets x 4 arms x 3 seeds):

* Regime-matched dispersion recalibration: a scalar ``c = mean(z^2)`` fit on
  the chronological tail of validation z-scores, applied as
  ``sigma' = sqrt(c) * sigma``.  The static whole-validation ``c`` HURT the
  raw BTC/ETH arms (test NLL +0.0161 / +0.0178) because validation is a
  high-volatility slice; anchoring ``c`` on the last 25-50% of validation --
  the window immediately adjacent to test -- turned that damage into a gain
  (BTC raw_f6 -0.0081 via ``val_tail50``, ETH raw_f6 -0.0079 via
  ``val_tail25``; ``results/phase11/verdict.json``,
  ``q1_regime_matched_c_where_static_failed``).

* Split-conformal central intervals: multipliers on sigma equal to a
  finite-sample quantile of validation ``|z|``, giving test marginal
  coverage 0.495 / 0.804 / 0.953 at nominal 0.50 / 0.80 / 0.95 (worst 95%
  cell 0.919) at 1.07x the plain Gaussian interval width
  (``results/phase11/conformal.json`` seed means).

Split discipline (inherited from phase 11, and the caller's responsibility
to preserve): every statistic here is fit on validation or train-tail z
ONLY; the test split is scored once, never fitted on.  Note that ``z`` (the
calibration split) need not have the same length as ``sigma`` (the
application split) -- phase 11 fits on ~1000 validation anchors and applies
to a disjoint test split of similar size.

Scope and honesty (phase 11's own conclusions, kept attached to the code):
the conformal layer guarantees MARGINAL coverage only.  It assumes
exchangeability between calibration and application splits; it does not
deliver conditional calibration (phase 11 measured per-time-decile 95%
coverage spreads up to ~0.09 on test), and it does not improve the NLL of
the underlying Gaussian predictive (the likelihood is unchanged).  A scalar
``c`` changes sigma only; it cannot repair a tail-shape error, which is
why the conformal multiplier (a quantile of realized ``|z|``) subsumes any
static dispersion correction for coverage: the quantile of ``|z|/sqrt(c)``
times ``sqrt(c)`` is the quantile of ``|z|``.

This module is pure NumPy on plain 1-D arrays.  It deliberately imports
nothing from ``bayesian_neural`` (no config/training/model) so it stays
immune to changes in the training stack.

Primitive semantics are ported from ``scripts/phase11_calibration.py``
(``tail_window``, ``fit_calibration_constants``, ``conformal_quantile``);
``tests/test_calibration.py`` asserts bit-level equality against that
script on shared supported inputs. Unlike the script, unsupported conformal
levels raise rather than silently clamping the rank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

__all__ = [
    "CalibratedIntervals",
    "apply_dispersion_scale",
    "calibrate_intervals",
    "conformal_multipliers",
    "fit_center_offset",
    "fit_dispersion_scale",
]

_DEFAULT_LEVELS = (0.5, 0.8, 0.95)


def _validated_vector(values: Iterable[float], name: str) -> np.ndarray:
    """Return ``values`` as a finite, non-empty, 1-D float64 array."""
    if not isinstance(values, (np.ndarray, list, tuple)):
        values = list(values)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(array).all():
        count = int((~np.isfinite(array)).sum())
        raise ValueError(f"{name} must be finite ({count} non-finite entries)")
    return array


def fit_dispersion_scale(z: Iterable[float], tail_fraction: float = 1.0) -> float:
    """Mean of ``z**2`` over the chronological last ``tail_fraction`` of z.

    This is the scalar variance recalibration constant ``c`` of phase 11:
    ``c`` multiplies the predictive variance, i.e. ``sigma' = sqrt(c)*sigma``
    (use :func:`apply_dispersion_scale`).  Window semantics are ported
    exactly from ``scripts/phase11_calibration.py::tail_window``:
    ``count = max(1, int(len(z) * tail_fraction))`` (integer truncation), so
    e.g. 7 points at ``tail_fraction=0.5`` keep the last 3.

    Args:
        z: 1-D finite array of z-scores ``z = (y - mu) / sigma`` from the
            calibration split, in chronological order.  Phase 11 fits this
            on validation only (never test).
        tail_fraction: fraction in ``(0, 1]`` of the trailing window to use.
            ``1.0`` is the static whole-split ``c`` (the phase-9 baseline);
            phase 11 found ``0.25`` / ``0.5`` (the window adjacent to test)
            superior where the volatility regime shifts: static ``c`` cost
            BTC raw_f6 +0.0161 and ETH raw_f6 +0.0178 test NLL while the
            regime-matched window gained -0.0081 (``val_tail50``) and
            -0.0079 (``val_tail25``) respectively
            (``results/phase11/verdict.json``).

    Returns:
        The recalibration constant ``c`` as a Python float.  The result is
        clamped at ``np.finfo(np.float64).tiny`` exactly as
        ``fit_calibration_constants`` does in the phase-11 script, so a
        degenerate all-zero ``z`` yields ``tiny`` rather than ``c = 0``
        (which would collapse every interval).  For any realistic input the
        clamp is a no-op and ``tail_fraction=1.0`` equals the plain
        ``mean(z**2)`` bitwise.

    Raises:
        ValueError: if ``z`` is empty / non-finite / not 1-D, or
            ``tail_fraction`` is not in ``(0, 1]``.
    """
    array = _validated_vector(z, "z")
    fraction = float(tail_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(f"tail_fraction must be in (0, 1], got {tail_fraction!r}")
    count = max(1, int(array.size * fraction))
    window = array[-count:]
    mean_square = float(np.mean(window**2))
    return max(mean_square, float(np.finfo(np.float64).tiny))


def fit_center_offset(
    residuals: Iterable[float], tail_fraction: float = 1.0
) -> float:
    """Mean of ``residuals`` (``y - mu``) over the trailing ``tail_fraction``.

    Removes systematic center bias on a held-out split independently of
    dispersion calibration.
    """
    array = _validated_vector(residuals, "residuals")
    fraction = float(tail_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(f"tail_fraction must be in (0, 1], got {tail_fraction!r}")
    count = max(1, int(array.size * fraction))
    return float(np.mean(array[-count:]))


def apply_dispersion_scale(sigma: Iterable[float], scale: float) -> np.ndarray:
    """Scale standard deviations by ``sqrt(scale)`` (variance by ``scale``).

    Phase 11 applies the validation-fit constant ``c`` as
    ``variance' = c * variance``, i.e. ``sigma' = sqrt(c) * sigma``.

    Args:
        sigma: 1-D finite array of predictive standard deviations
            (non-negative; zeros are allowed but yield degenerate,
            zero-width intervals).
        scale: the constant ``c`` from :func:`fit_dispersion_scale`; must
            be finite and strictly positive.

    Returns:
        New array ``sigma * sqrt(scale)``.

    Raises:
        ValueError: if ``sigma`` is empty / non-finite / negative / not
            1-D, or ``scale`` is not finite and > 0.
    """
    array = _validated_vector(sigma, "sigma")
    if np.any(array < 0.0):
        raise ValueError("sigma must be non-negative")
    constant = float(scale)
    if not np.isfinite(constant) or constant <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    return array * np.sqrt(constant)


def conformal_multipliers(
    z: Iterable[float], levels: Iterable[float] = _DEFAULT_LEVELS
) -> dict[float, float]:
    """Split-conformal central-interval multipliers on sigma.

    The nonconformity score is the sigma-standardized absolute validation
    residual ``|z|``.  For each level ``p`` the multiplier is the
    ``ceil((n+1) * p)``-th smallest score. Unlike the phase-11 reference,
    ranks above ``n`` raise rather than silently losing the guarantee.
    The central interval on a new point is ``mu +/- q * sigma``.

    Finite-sample guarantee: for a new EXCHANGEABLE point, split conformal
    covers with probability at least ``p`` marginally, because the new
    score is at most the calibration set's k-th smallest score with
    probability ``k/(n+1)`` for continuous scores, where
    ``k = ceil((n+1)p) <= n``; the
    ``+1`` in the rank (instead of the plug-in ``n*p``) is exactly what
    buys the guarantee at finite ``n``.  In expectation the coverage is at
    less than ``p + 1/(n+1)`` for continuous scores; ties can increase coverage.
    The largest supported level is ``n/(n+1)``. Validity also assumes the
    predictor was fit independently of calibration labels. This repo selects
    checkpoints on the same validation labels (``training.py``), so its
    measured validation-calibrated coverage is empirical, not guaranteed.

    Limits (phase 11's honesty notes, confirmed on test): the guarantee is
    MARGINAL only -- it assumes calibration and application data are
    exchangeable (i.i.d. or stationary), it does NOT deliver conditional
    calibration (per-time-decile 95% coverage spread up to ~0.09 on the
    phase-11 test splits), and it does NOT improve the NLL of the Gaussian
    predictive, because the likelihood itself is untouched.  Because the
    multiplier is a quantile of realized ``|z|``, conformalizing after any
    scalar dispersion correction ``c`` yields the identical interval
    (quantile of ``|z|/sqrt(c)`` times ``sqrt(c)`` is the quantile of
    ``|z|``): conformal subsumes static dispersion correction for
    coverage.  Measured on phase 11 (16 arm x asset seed-mean cells, n =
    886-1101 validation anchors): test marginal coverage 0.495 / 0.804 /
    0.953 at nominal 0.50 / 0.80 / 0.95, worst 95% cell 0.919, at 1.07x
    the Gaussian-interval width on average.

    Args:
        z: 1-D finite array of validation z-scores (chronological order is
            irrelevant here -- the scores are sorted internally).
        levels: coverage levels, each in ``(0, n/(n+1)]``. A finite
            calibration set cannot support ``p = 1.0`` with a finite
            order-statistic multiplier.

    Returns:
        Dict mapping each level (as float) to its multiplier (Python
        float).  Duplicate levels collapse to one entry.

    Raises:
        ValueError: if ``z`` is empty / non-finite / not 1-D, or any level
            is not finite and in ``(0, 1]``, or its required rank exceeds n.
    """
    array = _validated_vector(z, "z")
    scores = np.sort(np.abs(array))
    n = scores.size
    result: dict[float, float] = {}
    for level in levels:
        probability = float(level)
        if not np.isfinite(probability) or not 0.0 < probability <= 1.0:
            raise ValueError(f"levels must be in (0, 1], got {level!r}")
        rank = int(np.ceil((n + 1) * probability))
        if rank > n:
            raise ValueError(
                f"level {probability!r} requires rank {rank} > n={n}; "
                f"largest achievable level with a finite-sample guarantee is "
                f"n/(n+1) = {n / (n + 1)!r}"
            )
        result[probability] = float(scores[rank - 1])
    return result


@dataclass(frozen=True)
class CalibratedIntervals:
    """Result of :func:`calibrate_intervals`.

    Attributes:
        mu: the (uncalibrated) predictive centers, copied as float64.  The
            phase-11 layer changes only dispersion and interval
            multipliers; the center is passed through unchanged.
        sigma: calibrated standard deviations ``sqrt(scale) * sigma``.
        scale: the fitted dispersion constant ``c``
            (:func:`fit_dispersion_scale`).
        multipliers: mapping of coverage level to conformal multiplier on
            ``sigma`` (:func:`conformal_multipliers`).  A central interval
            at level ``p`` is ``mu - q*sigma, mu + q*sigma`` with
            ``q = multipliers[p]``.
    """

    mu: np.ndarray
    sigma: np.ndarray
    scale: float
    multipliers: dict[float, float]


def calibrate_intervals(
    mu: Iterable[float],
    sigma: Iterable[float],
    z: Iterable[float],
    tail_fraction: float = 1.0,
    levels: Iterable[float] = _DEFAULT_LEVELS,
) -> CalibratedIntervals:
    """Fit both phase-11 calibration pieces and apply them in one call.

    Convenience wrapper: ``c = fit_dispersion_scale(z, tail_fraction)``,
    ``sigma' = apply_dispersion_scale(sigma, c)``, ``q =
    conformal_multipliers(z / sqrt(c), levels)``. Multipliers apply to the
    returned calibrated sigma, so dispersion is not counted twice: interval
    widths equal the unscaled conformal widths and are invariant to splitting
    scale between ``z`` and ``sigma``. ``z`` is the calibration split
    (validation); ``mu``/``sigma`` are the application split (test) and may
    have a different length than ``z`` -- phase 11 fits on validation and
    applies to a disjoint test split.

    Split-conformal validity requires exchangeable calibration/application
    scores and a predictor fit independently of calibration labels. Here,
    checkpoint selection uses the same validation labels (``training.py``),
    so measured coverage is empirical, not guaranteed, even without regime
    shift. Unsupported finite-sample levels raise as in
    :func:`conformal_multipliers`.

    Args:
        mu: 1-D finite predictive means on the application split.
        sigma: 1-D finite non-negative predictive standard deviations on
            the application split, same length as ``mu``.
        z: 1-D finite validation z-scores to fit on.
        tail_fraction: trailing fraction of ``z`` for the dispersion
            constant (see :func:`fit_dispersion_scale`).
        levels: coverage levels for the conformal multipliers (see
            :func:`conformal_multipliers`).

    Returns:
        A frozen :class:`CalibratedIntervals`.

    Raises:
        ValueError: on any invalid input (see the wrapped functions), or
            when ``mu`` and ``sigma`` have different shapes.
    """
    center = _validated_vector(mu, "mu")
    spread = _validated_vector(sigma, "sigma")
    z_vector = _validated_vector(z, "z")
    if center.shape != spread.shape:
        raise ValueError(
            "mu and sigma must have the same shape, got "
            f"{center.shape} vs {spread.shape}"
        )
    scale = fit_dispersion_scale(z_vector, tail_fraction=tail_fraction)
    multipliers = conformal_multipliers(z_vector / np.sqrt(scale), levels=levels)
    return CalibratedIntervals(
        mu=np.array(center, dtype=np.float64, copy=True),
        sigma=apply_dispersion_scale(spread, scale),
        scale=scale,
        multipliers=multipliers,
    )
