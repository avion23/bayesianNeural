import numpy as np
import polars as pl

import pytest

from scripts.diagnose_forward_signal import (
    build_examples,
    circular_block_mean_ci,
    run_diagnostic,
)


def _bars(minutes):
    close = np.exp(np.arange(len(minutes), dtype=float) * 0.001)
    return pl.DataFrame({
        "timestamp": pl.Series(minutes.astype("datetime64[us]")).cast(pl.Datetime("us", "UTC")),
        "open": close,
        "high": close * 1.001,
        "low": close * 0.999,
        "close": close,
        "volume": np.ones(len(close)),
    })


def test_forward_target_alignment_and_gap_crossings():
    start = np.datetime64("2024-01-01T00:00")
    minutes = start + np.arange(100).astype("timedelta64[m]")
    frame = _bars(minutes)
    _, target, indexes = build_examples(frame, horizon=3, lookback=5)
    assert indexes[0] == 5
    assert np.allclose(target, 0.003)

    minutes[50:] += np.timedelta64(1, "m")
    _, _, indexes = build_examples(_bars(minutes), horizon=3, lookback=5)
    assert not any(47 <= index <= 54 for index in indexes)


def test_circular_block_ci_reports_observed_paired_mean():
    differences = np.arange(11, dtype=float)
    result = circular_block_mean_ci(differences, block_size=4, reps=50, seed=7)
    assert result["mean"] == np.mean(differences)
    assert result["method"] == "fixed-length circular moving-block bootstrap"
    assert len(result["ci95"]) == 2


def test_signal_diagnostic_rejects_duplicate_market_events():
    start = np.datetime64("2024-01-01T00:00")
    minutes = start + np.arange(200).astype("timedelta64[m]")
    frame = _bars(minutes)
    with pytest.raises(ValueError, match="unique market timestamps"):
        run_diagnostic(pl.concat([frame, frame.head(1)]), horizon=3, lookback=5)
