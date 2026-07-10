from datetime import datetime, timezone

import polars as pl
import pytest

from scripts import clean_processed_btc
from scripts.clean_processed_btc import (
    gap_ranges,
    normalize,
    require_parquet_path,
    sha256,
    split_duplicates,
)
from scripts.regenerate_btc_parquet import regenerate


def bars():
    return pl.DataFrame({
        "exchange": ["binance"] * 3,
        "symbol": ["BTC_USDT"] * 3,
        "timeframe": ["1m"] * 3,
        "timestamp": ["2024-01-01 00:00:00", "2024-01-01 00:01:00", "2024-01-01 00:03:00"],
        "open": [100.0, 101.0, 102.0], "high": [101.0, 102.0, 103.0],
        "low": [99.0, 100.0, 101.0], "close": [100.5, 101.5, 102.5],
        "volume": [1.0, 2.0, 3.0], "reward": [999.0, 999.0, 999.0],
    })


def test_normalize_removes_future_reward_and_declares_utc():
    clean = normalize(bars())
    assert "reward" not in clean.columns
    assert clean.schema["timestamp"].time_zone == "UTC"
    zulu = bars().with_columns(
        pl.col("timestamp").str.to_datetime().dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    assert normalize(zulu).schema["timestamp"].time_zone == "UTC"


def test_duplicate_split_removes_exact_and_quarantines_all_conflicts():
    clean = normalize(bars())
    duplicate = pl.concat([clean, clean.head(1)])
    safe, conflicts, exact_removed = split_duplicates(duplicate)
    assert len(safe) == 3
    assert len(conflicts) == 0
    assert exact_removed == 1

    changed = clean.head(1).with_columns(pl.lit(98.0).alias("low"))
    safe, conflicts, exact_removed = split_duplicates(pl.concat([clean, changed]))
    assert len(safe) == 2
    assert len(conflicts) == 2
    assert exact_removed == 0


def test_gap_ranges_uses_consecutive_utc_minutes():
    clean = normalize(bars())
    assert gap_ranges(clean) == [
        (
            int(datetime(2024, 1, 1, 0, 2, tzinfo=timezone.utc).timestamp() * 1000),
            int(datetime(2024, 1, 1, 0, 2, tzinfo=timezone.utc).timestamp() * 1000),
        )
    ]


def test_invalid_ohlc_fails_closed():
    bad = bars().with_columns(pl.lit(200.0).alias("low"))
    with pytest.raises(ValueError, match="invalid OHLCV"):
        normalize(bad)


def test_csv_input_is_rejected():
    with pytest.raises(ValueError, match="must be Parquet"):
        require_parquet_path(__import__("pathlib").Path("btc_training.csv"))


def test_apply_writes_only_parquet_and_compact_manifest(tmp_path, monkeypatch):
    data = tmp_path / "processed"
    data.mkdir()
    frame = normalize(bars().head(2))
    frame.write_parquet(data / "btc_training.parquet")
    original = sha256(data / "btc_training.parquet")
    monkeypatch.setattr(
        "sys.argv", ["clean_processed_btc.py", "--data-dir", str(data), "--apply"]
    )
    clean_processed_btc.main()
    manifest = __import__("json").loads(
        (data / "btc_training.audit.json").read_text()
    )
    assert manifest["before_sha256"] == original
    assert manifest["after_sha256"] == sha256(data / "btc_training.parquet")
    assert not (data / "backups").exists()
    assert not (data / "btc_training.csv").exists()


def test_regenerate_excludes_derived_reward(tmp_path):
    raw = tmp_path / "raw.csv"
    bars().drop("exchange", "symbol", "timeframe", "reward").write_csv(raw)
    output = tmp_path / "btc_training.parquet"
    result = regenerate(raw, output)
    assert result.columns == [
        "exchange", "symbol", "timeframe", "timestamp",
        "open", "high", "low", "close", "volume",
    ]
    assert "reward" not in pl.read_parquet(output).columns
