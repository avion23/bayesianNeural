"""Arithmetic and limit checks for the volatility-only calculator."""

import math

import pytest

from bayesian_neural.fair_value import fair_value, main, prob_up, sigma_remaining


def test_zero_move():
    assert all(prob_up(0, s) == .5 for s in (.0001, 1, 100))


def test_monotone_move():
    ps = [prob_up(x, .0027) for x in (-.01, -.001, 0, .001, .01)]
    assert all(a < b for a, b in zip(ps, ps[1:]))


def test_sigma_softens_positive_move():
    ps = [prob_up(.001, s) for s in (.001, .002, .004)]
    assert ps[0] > ps[1] > ps[2] > .5
    # For a negative move uncertainty increases P(up) toward 0.5 instead.
    assert prob_up(-.001, .001) < prob_up(-.001, .004) < .5


def test_nonpositive_sigma_limits():
    for s in (0, -1):
        assert [prob_up(x, s) for x in (-1, 0, 1)] == [0, .5, 1]


def test_expiry_limits():
    assert [fair_value(100, p, 0, .0027)["p_up"] for p in (99, 100, 101)] == [0, .5, 1]
    assert sigma_remaining(.0027, -1) == 0


def test_time_scaling():
    assert sigma_remaining(.0027, 15) == .0027
    assert sigma_remaining(.0027, 15 / 4) == .0027 / 2
    assert sigma_remaining(.01, 5, 20) == .005


def test_exact_cdf_and_example():
    assert prob_up(1, 1) == pytest.approx(.8413447460685429)
    assert prob_up(-1, 1) == pytest.approx(.15865525393145707)
    assert prob_up(.0005, .0027) == pytest.approx(.57346, abs=.00002)


def test_fair_value_and_edge():
    result = fair_value(100, 100 * math.exp(.001), 15, .001, market_yes=.6)
    assert result["p_up"] == pytest.approx(prob_up(1, 1))
    assert result["fair_yes"] == result["p_up"]
    assert result["fair_no"] == result["p_down"] == 1 - result["p_up"]
    assert result["edge"] == result["p_up"] - .6
    assert "edge" not in fair_value(100, 100, 15, .001)


def test_invalid_prices_and_window():
    with pytest.raises(ValueError):
        fair_value(0, 100, 15, .001)
    with pytest.raises(ValueError):
        sigma_remaining(.001, 15, 0)
    with pytest.raises(ValueError):
        sigma_remaining(-.001, 15, 15)
    with pytest.raises(ValueError):
        fair_value(100, 100, 15, .001, market_yes=1.5)
    with pytest.raises(ValueError):
        prob_up(float("nan"), .001)


def test_gauss_hermite_marginalized_prob_up():
    # Zero log_sigma_std matches exact point plug-in.
    point = prob_up(.001, .002, log_sigma_std=0.0)
    assert point == pytest.approx(prob_up(.001, .002))
    # Epistemic uncertainty over log-volatility softens extreme confidence toward 0.5.
    uncertain = prob_up(.004, .002, log_sigma_std=0.6)
    assert .5 < uncertain < prob_up(.004, .002, log_sigma_std=0.0)
    assert prob_up(0.0, .002, log_sigma_std=0.5) == pytest.approx(.5)


def test_cli_main(capsys):
    main(["--strike", "100", "--current", "100", "--minutes-left", "10",
          "--sigma15", ".0027", "--market-yes", ".4"])
    output = capsys.readouterr().out
    assert "Probability up: 50.00%" in output
    assert "Fair YES: 0.500000" in output
    assert "Edge (fair minus market): +0.100000" in output
