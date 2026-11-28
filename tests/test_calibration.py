"""Tests for bayesian_neural/calibration.py (the phase-11 calibration port).

Three layers, mirroring how the phase-11 layer itself was validated:

* Bitwise / hand-computed values for the dispersion window and the
  finite-sample conformal rank.
* A reproduction check against ``scripts/phase11_calibration.py``: the
  script is loaded with importlib (it has a ``__main__`` guard, so nothing
  executes) and both primitives are asserted EXACTLY equal on shared
  synthetic inputs.  The script imports ``bayesian_neural.training`` /
   ``config`` at module level; import failures fail the reproduction checks
   closed rather than substituting copied formulas.
* Statistical checks on synthetic iid N(0,1) z-scores: empirical conformal
  coverage against the finite-sample expectation, and convergence of the
  multipliers to the Gaussian quantiles for large calibration sets.
"""

from __future__ import annotations

import dataclasses
import importlib.util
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
# Reference: scripts/phase11_calibration.py (imported, fail closed)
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


def _require_phase11_module():
    try:
        return _load_phase11_module()
    except Exception as exc:
        pytest.fail(
            "Cannot import committed phase-11 reproduction reference "
            f"scripts/phase11_calibration.py: {type(exc).__name__}: {exc}"
        )


def _reference_static_c(z: np.ndarray) -> float:
    """Script's static_val variant: mean(z^2), clamped at float64 tiny."""
    return _require_phase11_module().fit_calibration_constants(z, z)["static_val"]["c"]


def _reference_tail_c(z: np.ndarray, fraction: float) -> float:
    """Script's val_tail25/50 variant: mean of the last window of z^2."""
    label = f"val_tail{int(round(fraction * 100))}"
    return _require_phase11_module().fit_calibration_constants(z, z)[label]["c"]


def _reference_conformal_quantile(z: np.ndarray, level: float) -> float:
    """Script's conformal_quantile on |z| with the (n+1) rank correction."""
    return _require_phase11_module().conformal_quantile(np.abs(z), level * 100.0)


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
            if np.ceil((size + 1) * level) > size:
                continue  # Deliberate fail-closed divergence from reference.
            multiplier = conformal_multipliers(z, levels=(level,))[level]
            assert multiplier == _reference_conformal_quantile(z, level)


@pytest.mark.parametrize(
    "reproduction",
    [test_reproduction_dispersion_c_matches_phase11_script,
     test_reproduction_conformal_multipliers_match_phase11_script],
)
def test_reproduction_fails_closed_on_reference_import_error(monkeypatch, reproduction):
    def broken_import():
        raise ImportError("injected reference failure")

    monkeypatch.setitem(globals(), "_load_phase11_module", broken_import)
    with pytest.raises(pytest.fail.Exception, match="injected reference failure"):
        reproduction()


@pytest.mark.parametrize("n", range(1, 31))
@pytest.mark.parametrize("level", (0.5, 0.8, 0.9, 0.95, 0.99, 1.0))
def test_conformal_small_n_exact_ranks_and_exchangeable_coverage(n, level):
    rng = np.random.default_rng(n)
    draws = rng.normal(size=n + 1)
    rank = int(np.ceil((n + 1) * level))
    if rank > n:
        with pytest.raises(ValueError, match="largest achievable level"):
            conformal_multipliers(draws[:-1], levels=(level,))
        return

    covered = 0
    # Exhaust every possible held-out point of this continuous iid sample.
    # Exchangeability makes their average EXACTLY rank/(n+1), without MC noise.
    for held_out in range(n + 1):
        calibration = np.delete(draws, held_out)
        q = conformal_multipliers(calibration, levels=(level,))[level]
        assert q == np.sort(np.abs(calibration))[rank - 1]
        covered += abs(draws[held_out]) <= q
    assert covered / (n + 1) == rank / (n + 1)
    assert rank / (n + 1) >= level


def test_conformal_rank_semantics_hand_computed():
    # n=10: rank = ceil((n+1)*p); |z| sorted ascending.
    multipliers = conformal_multipliers(Z10, levels=(0.5, 0.8))
    # p=0.50 -> ceil(5.5) = 6 -> 6th smallest |z|
    assert multipliers[0.5] == 1.1
    # p=0.80 -> ceil(8.8) = 9 -> 9th smallest |z|
    assert multipliers[0.8] == 2.0
    # p=0.95 requires rank 11, so n=10 cannot support the guarantee.
    with pytest.raises(ValueError, match="largest achievable level"):
        conformal_multipliers(Z10, levels=(0.95,))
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
    levels = (0.5, 0.8, 0.9)
    covered = {level: 0 for level in levels}
    total = 0
    for _ in range(replications):
        calibration = rng.standard_normal(n_calibration)
        multipliers = conformal_multipliers(calibration, levels=levels)
        test_z = rng.standard_normal(n_test)
        for level in levels:
            covered[level] += int(np.sum(np.abs(test_z) <= multipliers[level]))
        total += n_test
    expectations = {0.5: 5 / 10, 0.8: 8 / 10, 0.9: 9 / 10}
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
@pytest.mark.parametrize("tail_fraction", (0.25, 0.5, 1.0))
def test_calibrate_intervals_scale_split_invariance(tail_fraction):
    rng = np.random.default_rng(41)
    z = rng.standard_normal(120) * 1.2
    mu = rng.normal(0.0, 0.1, size=40)
    sigma = np.abs(rng.normal(1.0, 0.1, size=40)) + 0.05
    result = calibrate_intervals(
        mu, sigma, z, tail_fraction=tail_fraction, levels=(0.5, 0.9)
    )
    assert isinstance(result, CalibratedIntervals)
    for s in (0.1, 0.5, 2.0, 10.0):
        split = calibrate_intervals(
            mu, s * sigma, z / s, tail_fraction=tail_fraction, levels=(0.5, 0.9)
        )
        for p in result.multipliers:
            width = result.multipliers[p] * result.sigma
            split_width = split.multipliers[p] * split.sigma
            np.testing.assert_allclose(mu - width, split.mu - split_width, atol=1e-14)
            np.testing.assert_allclose(mu + width, split.mu + split_width, atol=1e-14)
    np.testing.assert_array_equal(result.mu, mu)  # center passes through
    assert not np.shares_memory(result.mu, mu)  # defensive copy
    assert not np.shares_memory(result.sigma, sigma)


def test_calibrate_intervals_nonunit_dispersion_regression():
    # c=4, unscaled |z| order statistic at 80% is 2. Dispersion must not
    # multiply the half-width by sqrt(c) a second time (the old result was 4).
    z = np.tile([-2.0, 2.0], 50)
    result = calibrate_intervals([3.0], [1.0], z, levels=(0.8,))
    assert result.scale == 4.0
    assert result.sigma[0] == 2.0
    assert result.multipliers[0.8] == 1.0
    assert result.multipliers[0.8] * result.sigma[0] == 2.0


@pytest.mark.parametrize("sigma_scale", (0.5, 1.0, 3.0))
def test_calibrate_intervals_fresh_normal_coverage(sigma_scale):
    rng = np.random.default_rng(123)
    # Physical residual SD=2; calibration and deployment use the SAME
    # predicted-sigma convention, including deliberately mis-scaled sigmas.
    z = 2.0 * rng.normal(size=50_000) / sigma_scale
    sigma = sigma_scale * rng.uniform(0.5, 2.0, size=100_000)
    mu = rng.normal(size=sigma.size)
    y = mu + (2.0 / sigma_scale) * sigma * rng.normal(size=sigma.size)
    result = calibrate_intervals(mu, sigma, z)
    for p, q in result.multipliers.items():
        coverage = np.mean(np.abs(y - result.mu) <= q * result.sigma)
        assert coverage == pytest.approx(p, abs=0.01)


def test_calibrate_intervals_surfaces_unsupported_level():
    with pytest.raises(ValueError, match=r"n/\(n\+1\) = 0.9"):
        calibrate_intervals([0.0], [1.0], np.ones(9), levels=(0.95,))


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
    result = calibrate_intervals(np.zeros(2), np.ones(2), Z10, levels=(0.8,))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.scale = 2.0  # type: ignore[misc]


def test_calibrate_intervals_accepts_single_pass_generator():
    gen = (float(val) for val in Z10)
    result = calibrate_intervals(np.zeros(2), np.ones(2), gen, levels=(0.5, 0.8))
    expected = calibrate_intervals(np.zeros(2), np.ones(2), Z10, levels=(0.5, 0.8))
    assert result.scale == expected.scale
    assert result.multipliers == expected.multipliers
