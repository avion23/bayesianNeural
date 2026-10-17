"""Tests for bayesian_neural/calibration.py (the phase-11 calibration port).

Three layers, mirroring how the phase-11 layer itself was validated:

* Bitwise / hand-computed values for the dispersion window and the
  finite-sample conformal rank.
* A reproduction check against ``scripts/phase11_calibration.py``: the
  script is loaded with importlib (it has a ``__main__`` guard, so nothing
  executes) and both primitives are asserted EXACTLY equal on shared
  synthetic inputs.  The script imports ``bayesian_neural.training`` /
  ``config`` at module level; if concurrent edits to those files transiently
  break that import, the reference values fall back to a verbatim replica of
  the script's formulas (flagged with a warning) so the equality check
  remains meaningful.
* Statistical checks on synthetic iid N(0,1) z-scores: empirical conformal
  coverage against the finite-sample expectation, and convergence of the
  multipliers to the Gaussian quantiles for large calibration sets.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from bayesian_neural.calibration import (
    CalibratedIntervals,
    apply_dispersion_scale,
    calibrate_intervals,
    conformal_multipliers,
    fit_dispersion_scale,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Hand-checkable example used across several tests (n = 10).
Z10 = np.array([0.3, -1.2, 0.7, 2.0, -0.05, 1.1, -0.9, 0.4, 1.6, -2.2])
# |z| sorted: [0.05, 0.3, 0.4, 0.7, 0.9, 1.1, 1.2, 1.6, 2.0, 2.2]


# --------------------------------------------------------------------------- #
# Reference: scripts/phase11_calibration.py (imported, with verbatim fallback)
# --------------------------------------------------------------------------- #
def _load_phase11_module():
    path = REPO_ROOT / "scripts" / "phase11_calibration.py"
    spec = importlib.util.spec_from_file_location(
        "_phase11_calibration_reference", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    _PHASE11 = _load_phase11_module()
    _PHASE11_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - depends on concurrent edits
    _PHASE11 = None
    _PHASE11_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    warnings.warn(
        "scripts/phase11_calibration.py could not be imported "
        f"({_PHASE11_IMPORT_ERROR}); reference values in the reproduction "
        "tests fall back to a verbatim replica of its formulas",
        stacklevel=1,
    )

_TINY = float(np.finfo(np.float64).tiny)


def _reference_static_c(z: np.ndarray) -> float:
    """Script's static_val variant: mean(z^2), clamped at float64 tiny."""
    if _PHASE11 is not None:
        return _PHASE11.fit_calibration_constants(z, z)["static_val"]["c"]
    # Verbatim replica of scripts/phase11_calibration.py
    # (fit_calibration_constants, static_val branch) -- used only when the
    # script itself cannot be imported (see module docstring).
    return float(max(np.mean(np.asarray(z) ** 2), _TINY))


def _reference_tail_c(z: np.ndarray, fraction: float) -> float:
    """Script's val_tail25/50 variant: mean of the last window of z^2."""
    if _PHASE11 is not None:
        label = f"val_tail{int(round(fraction * 100))}"
        return _PHASE11.fit_calibration_constants(z, z)[label]["c"]
    # Verbatim replica of tail_window + fit_calibration_constants:
    # count = max(1, int(n * fraction)); c = max(mean(window**2), tiny).
    array = np.asarray(z)
    count = max(1, int(len(array) * fraction))
    return float(max(np.mean(array[-count:] ** 2), _TINY))


def _reference_conformal_quantile(z: np.ndarray, level: float) -> float:
    """Script's conformal_quantile on |z| with the (n+1) rank correction."""
    if _PHASE11 is not None:
        return _PHASE11.conformal_quantile(np.abs(z), level * 100.0)
    # Verbatim replica of conformal_quantile: the script takes the level in
    # percent and uses rank = ceil((n+1) * level/100) clamped to [1, n].
    ordered = np.sort(np.abs(np.asarray(z)))
    rank = int(np.ceil((len(ordered) + 1) * (level * 100.0) / 100.0))
    rank = min(max(rank, 1), len(ordered))
    return float(ordered[rank - 1])


# --------------------------------------------------------------------------- #
# Dispersion scale: bitwise and hand-computed values
# --------------------------------------------------------------------------- #
def test_full_window_bitwise_equals_plain_mean_z_squared():
    rng = np.random.default_rng(2026)
    z = rng.standard_normal(1080) * rng.uniform(0.5, 2.0, size=1080)
    expected = float(np.mean(z**2))
    assert fit_dispersion_scale(z) == expected
    assert fit_dispersion_scale(z, tail_fraction=1.0) == expected
    # Accepts plain lists / other array-likes too.
    as_list = [0.5, -1.5, 2.0]
    assert fit_dispersion_scale(as_list) == float(np.mean(np.asarray(as_list) ** 2))


def test_tail_window_hand_computed():
    # count = max(1, int(10 * 0.25)) = 2 -> last two elements.
    expected_25 = float(np.mean(np.array([1.6, -2.2]) ** 2))
    assert fit_dispersion_scale(Z10, tail_fraction=0.25) == expected_25
    assert expected_25 == pytest.approx((1.6**2 + 2.2**2) / 2.0)  # 3.7
    # count = int(10 * 0.5) = 5 -> last five elements.
    expected_50 = float(np.mean(np.array([1.1, -0.9, 0.4, 1.6, -2.2]) ** 2))
    assert fit_dispersion_scale(Z10, tail_fraction=0.5) == expected_50
    assert expected_50 == pytest.approx(9.58 / 5.0)  # 1.916


def test_tail_window_integer_truncation():
    # int(7 * 0.5) = 3 (floor), not 3.5 -> last three elements.
    z7 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    expected = float(np.mean(np.array([5.0, 6.0, 7.0]) ** 2))
    assert fit_dispersion_scale(z7, tail_fraction=0.5) == expected
    assert expected == pytest.approx(110.0 / 3.0)


def test_degenerate_zero_z_clamped_like_phase11():
    # The phase-11 script clamps every c at float64 tiny so sigma' never
    # collapses to zero; the module ports that clamp.  A degenerate all-zero
    # window therefore yields tiny, not 0.0.
    z = np.zeros(5)
    assert fit_dispersion_scale(z) == np.finfo(np.float64).tiny
    assert fit_dispersion_scale(z) == _reference_static_c(z)


# --------------------------------------------------------------------------- #
# Reproduction vs scripts/phase11_calibration.py (exact equality)
# --------------------------------------------------------------------------- #
def test_reproduction_dispersion_c_matches_phase11_script():
    rng = np.random.default_rng(11)
    z = rng.standard_t(df=5.0, size=1080) * 1.1  # heavy-tailed, finite
    assert fit_dispersion_scale(z) == _reference_static_c(z)
    assert fit_dispersion_scale(z, tail_fraction=0.25) == _reference_tail_c(z, 0.25)
    assert fit_dispersion_scale(z, tail_fraction=0.5) == _reference_tail_c(z, 0.5)


def test_reproduction_conformal_multipliers_match_phase11_script():
    for seed, size in ((11, 1080), (3, 1101), (4, 9), (5, 1)):
        z = np.random.default_rng(seed).standard_normal(size)
        for level in (0.3, 0.5, 0.8, 0.95, 0.99, 1.0):
            multiplier = conformal_multipliers(z, levels=(level,))[level]
            assert multiplier == _reference_conformal_quantile(z, level)


def test_conformal_rank_semantics_hand_computed():
    # n=10: rank = ceil((n+1)*p); |z| sorted ascending.
    multipliers = conformal_multipliers(Z10, levels=(0.5, 0.8, 0.95))
    # p=0.50 -> ceil(5.5) = 6 -> 6th smallest |z|
    assert multipliers[0.5] == 1.1
    # p=0.80 -> ceil(8.8) = 9 -> 9th smallest |z|
    assert multipliers[0.8] == 2.0
    # p=0.95 -> ceil(10.45) = 11 -> clamped to n = 10 -> largest |z|
    assert multipliers[0.95] == 2.2
    # Rank clamps from below too: a (near-)zero level keeps the smallest |z|.
    assert conformal_multipliers(Z10, levels=(1e-9,))[1e-9] == 0.05


# --------------------------------------------------------------------------- #
# apply_dispersion_scale
# --------------------------------------------------------------------------- #
def test_apply_dispersion_scale_values():
    sigma = np.array([0.5, 2.0])
    scaled = apply_dispersion_scale(sigma, 1.21)  # sqrt = 1.1 exactly
    assert scaled == pytest.approx([0.55, 2.2])
    # scale = 1 is the identity, bitwise.
    identity = apply_dispersion_scale(sigma, 1.0)
    assert np.array_equal(identity, sigma)
    # The input is not modified.
    assert np.array_equal(sigma, [0.5, 2.0])


def test_apply_dispersion_scale_recovers_unit_dispersion():
    rng = np.random.default_rng(7)
    z = rng.standard_normal(300) * 1.3  # calibration window with z^2 ~ 1.69
    sigma = np.abs(rng.normal(1.0, 0.2, size=50)) + 0.01
    c = fit_dispersion_scale(z, tail_fraction=0.5)
    scaled = apply_dispersion_scale(sigma, c)
    np.testing.assert_array_equal(scaled, sigma * np.sqrt(c))
    # Variance semantics: if the application regime matches the calibration
    # window (raw z has mean square ~ c), the recalibrated z-scores
    # (y - mu) / (sqrt(c)*sigma) come back to unit dispersion.
    raw_z = np.sqrt(c) * rng.standard_normal(50)
    recalibrated_mean_square = float(np.mean((raw_z / np.sqrt(c)) ** 2))
    assert recalibrated_mean_square == pytest.approx(1.0, abs=0.25)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_z",
    [
        np.array([]),
        np.array([0.5, np.nan, 1.0]),
        np.array([0.5, np.inf]),
        np.ones((2, 3)),
    ],
)
def test_fit_dispersion_scale_rejects_bad_z(bad_z):
    with pytest.raises(ValueError):
        fit_dispersion_scale(bad_z)


@pytest.mark.parametrize("bad_fraction", [0.0, -0.25, 1.5, np.nan, np.inf])
def test_fit_dispersion_scale_rejects_bad_tail_fraction(bad_fraction):
    with pytest.raises(ValueError):
        fit_dispersion_scale(Z10, tail_fraction=bad_fraction)


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, np.inf, np.nan])
def test_apply_dispersion_scale_rejects_bad_scale(bad_scale):
    with pytest.raises(ValueError):
        apply_dispersion_scale(np.array([1.0, 2.0]), bad_scale)


def test_apply_dispersion_scale_rejects_bad_sigma():
    with pytest.raises(ValueError):
        apply_dispersion_scale(np.array([]), 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        apply_dispersion_scale(np.array([1.0, -0.5]), 1.0)
    with pytest.raises(ValueError):
        apply_dispersion_scale(np.array([1.0, np.nan]), 1.0)


@pytest.mark.parametrize(
    "bad_z",
    [np.array([]), np.array([0.5, np.nan]), np.array([-np.inf, 1.0]), np.ones((4, 1))],
)
def test_conformal_multipliers_rejects_bad_z(bad_z):
    with pytest.raises(ValueError):
        conformal_multipliers(bad_z)


@pytest.mark.parametrize("bad_level", [0.0, -0.5, 1.0001, 1.5, np.nan, np.inf])
def test_conformal_multipliers_rejects_bad_levels(bad_level):
    with pytest.raises(ValueError):
        conformal_multipliers(Z10, levels=(0.5, bad_level))


# --------------------------------------------------------------------------- #
# Statistical behavior on synthetic iid N(0,1) z
# --------------------------------------------------------------------------- #
def test_conformal_coverage_near_nominal_iid_gaussian():
    rng = np.random.default_rng(2026)
    levels = (0.5, 0.8, 0.95)
    n_calibration, n_test, replications = 250, 200, 20
    covered = {level: 0 for level in levels}
    total = 0
    for _ in range(replications):
        calibration = rng.standard_normal(n_calibration)
        multipliers = conformal_multipliers(calibration, levels=levels)
        test_z = rng.standard_normal(n_test)
        for level in levels:
            covered[level] += int(np.sum(np.abs(test_z) <= multipliers[level]))
        total += n_test
    for level in levels:
        empirical = covered[level] / total
        # Exact finite-sample expectation for unclamped ranks:
        # rank/(n+1) with rank = ceil((n+1)*level).
        rank = int(np.ceil((n_calibration + 1) * level))
        expected = rank / (n_calibration + 1)
        assert rank <= n_calibration  # no clamping at n=250
        assert empirical >= level - 0.01  # the >= nominal guarantee, MC-noise'd
        assert abs(empirical - expected) <= 0.02


def test_conformal_small_calibration_exact_rank_coverage():
    # With n=9 the (n+1) correction is large: P(new |z| <= k-th order
    # statistic of 9) = k/10 exactly, so the empirical coverage must land on
    # rank/10, not on the plug-in n*level quantile.
    rng = np.random.default_rng(31)
    n_calibration, n_test, replications = 9, 200, 50
    levels = (0.5, 0.8, 0.95)
    covered = {level: 0 for level in levels}
    total = 0
    for _ in range(replications):
        calibration = rng.standard_normal(n_calibration)
        multipliers = conformal_multipliers(calibration, levels=levels)
        test_z = rng.standard_normal(n_test)
        for level in levels:
            covered[level] += int(np.sum(np.abs(test_z) <= multipliers[level]))
        total += n_test
    expectations = {0.5: 5 / 10, 0.8: 8 / 10, 0.95: 9 / 10}  # 95% rank clamps to n
    for level in levels:
        empirical = covered[level] / total
        assert abs(empirical - expectations[level]) <= 0.02


def test_multipliers_approach_gaussian_quantiles_for_large_n():
    # For z ~ N(0,1) the level-p quantile of |z| is norm.ppf((1+p)/2); the
    # finite-sample rank is within O(1/n) of it.
    rng = np.random.default_rng(2027)
    z = rng.standard_normal(1_000_000)
    multipliers = conformal_multipliers(z, levels=(0.5, 0.8, 0.95))
    for level, multiplier in multipliers.items():
        gaussian = float(norm.ppf(0.5 + level / 2.0))
        assert multiplier >= gaussian * 0.995
        assert abs(multiplier - gaussian) <= 0.02 * gaussian


# --------------------------------------------------------------------------- #
# calibrate_intervals
# --------------------------------------------------------------------------- #
def test_calibrate_intervals_matches_the_individual_pieces():
    rng = np.random.default_rng(41)
    z = rng.standard_normal(120) * 1.2
    mu = rng.normal(0.0, 0.1, size=40)
    sigma = np.abs(rng.normal(1.0, 0.1, size=40)) + 0.05
    result = calibrate_intervals(mu, sigma, z, tail_fraction=0.5, levels=(0.5, 0.9))
    assert isinstance(result, CalibratedIntervals)
    scale = fit_dispersion_scale(z, tail_fraction=0.5)
    assert result.scale == scale
    np.testing.assert_array_equal(result.sigma, sigma * np.sqrt(scale))
    assert result.multipliers == conformal_multipliers(z, levels=(0.5, 0.9))
    np.testing.assert_array_equal(result.mu, mu)  # center passes through
    assert not np.shares_memory(result.mu, mu)  # defensive copy
    assert not np.shares_memory(result.sigma, sigma)


def test_calibrate_intervals_z_may_differ_in_length_from_sigma():
    # Phase-11 split discipline: fit on validation z, apply to a disjoint
    # test split -- the two need not be equally long.
    rng = np.random.default_rng(43)
    for n_z, n_test in ((5, 40), (300, 3)):
        z = rng.standard_normal(n_z)
        result = calibrate_intervals(
            np.zeros(n_test), np.ones(n_test), z, levels=(0.8,)
        )
        assert len(result.sigma) == n_test
        assert set(result.multipliers) == {0.8}


def test_calibrate_intervals_rejects_mismatched_mu_sigma():
    with pytest.raises(ValueError, match="same shape"):
        calibrate_intervals(np.zeros(3), np.ones(4), Z10)


def test_calibrate_intervals_is_frozen():
    result = calibrate_intervals(np.zeros(2), np.ones(2), Z10)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.scale = 2.0  # type: ignore[misc]
