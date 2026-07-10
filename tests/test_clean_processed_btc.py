from datetime import datetime, timezone

import polars as pl
import pytest

from scripts import clean_processed_btc
from scripts.clean_processed_btc import gap_ranges, normalize, sha256, split_duplicates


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


def test_apply_creates_hash_verified_reversible_backups(tmp_path, monkeypatch):
    data = tmp_path / "processed"
    data.mkdir()
    frame = normalize(bars().head(2))
    frame.write_parquet(data / "btc_training.parquet")
    frame.write_csv(data / "btc_training.csv")
    originals = {
        name: sha256(data / name)
        for name in ("btc_training.parquet", "btc_training.csv")
    }
    monkeypatch.setattr(
        "sys.argv", ["clean_processed_btc.py", "--data-dir", str(data), "--apply"]
    )
    clean_processed_btc.main()
    backups = list((data / "backups").iterdir())
    assert len(backups) == 1
    manifest = __import__("json").loads((backups[0] / "manifest.json").read_text())
    assert manifest["before_sha256"] == originals
    assert manifest["backup_sha256"] == originals
    for name, digest in originals.items():
        assert sha256(backups[0] / name) == digest
