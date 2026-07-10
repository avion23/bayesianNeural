#!/usr/bin/env python3
"""Deterministic wall/RSS/cProfile benchmark for the Parquet data pipeline."""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
import resource
import subprocess
import sys
import time

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.cma_optimize import _build_wf_folds_standalone, clear_fold_cache
from src.data_preparation import create_windows_from_features
from src.market_data import (
    canonicalize_market_data,
    contiguous_target_mask,
    read_parquet_market_data,
)
from src.preprocessing import BitcoinPreprocessor


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _resident_rss_bytes() -> int:
    """Return current resident bytes without an optional Python dependency."""
    if sys.platform == "darwin":
        output = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
        )
        return int(output.strip()) * 1024
    with open("/proc/self/statm") as stream:
        resident_pages = int(stream.read().split()[1])
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


def _profile(label, operation):
    profiler = cProfile.Profile()
    rss_before = _resident_rss_bytes()
    start = time.perf_counter()
    profiler.enable()
    value = operation()
    profiler.disable()
    elapsed = time.perf_counter() - start
    rss_after = _resident_rss_bytes()
    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, function), data in stats.stats.items():
        primitive, calls, total, cumulative, _ = data
        rows.append({
            "function": f"{Path(filename).name}:{line}({function})",
            "calls": calls, "self_seconds": total,
            "cumulative_seconds": cumulative,
        })
    rows.sort(key=lambda item: item["cumulative_seconds"], reverse=True)
    return value, {
        "label": label, "wall_seconds": elapsed,
        "rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
        "rss_delta_bytes": rss_after - rss_before,
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "cprofile_top": rows[:12],
    }


def _legacy_windows(features, targets, window_size, stride, mask):
    count = (min(len(features) - window_size, len(targets) - 1) // stride) + 1
    indices = np.arange(0, count * stride, stride, dtype=np.int32)
    view = np.lib.stride_tricks.as_strided(
        features,
        shape=(len(indices), window_size, features.shape[1]),
        strides=(stride * features.strides[0], features.strides[0], features.strides[1]),
        writeable=False,
    ).astype(np.float32)
    targets = targets[indices].astype(np.float32)
    valid = mask[indices]
    return view[valid], targets[valid]


def _worker(data_path: Path, rows: int) -> dict:
    result = {"rows_requested": rows, "stages": {}}
    eager, result["stages"]["ingestion_before_eager_full_then_tail"] = _profile(
        "ingestion_before_eager_full_then_tail",
        lambda: pl.read_parquet(data_path).tail(rows),
    )
    del eager
    df, result["stages"]["ingestion_after_lazy_tail_pushdown"] = _profile(
        "ingestion_after_lazy_tail_pushdown",
        lambda: read_parquet_market_data(data_path, tail_rows=rows),
    )
    df, result["stages"]["canonicalization"] = _profile(
        "canonicalization",
        lambda: canonicalize_market_data(df, exchange="binance", symbol="BTC_USDT"),
    )
    train = df.head(max(5000, int(rows * 0.6)))
    config = {
        "gamma": 0.997, "horizon": 15, "window_size": 120,
        "target_mode": "forward_return", "target_price_col": "close",
        "batch_size": 256,
    }

    def before_preprocessing():
        processor = BitcoinPreprocessor(horizon=15, gamma=0.997, target_mode="forward_return")
        processor.fit_normalization_stats(train, 120)
        return processor.preprocess_for_training(train, 120, fit_stats=False)

    legacy, result["stages"]["preprocessing_before_two_pass"] = _profile(
        "preprocessing_before_two_pass", before_preprocessing
    )
    processor = BitcoinPreprocessor(horizon=15, gamma=0.997, target_mode="forward_return")
    fused, result["stages"]["preprocessing_after_fused"] = _profile(
        "preprocessing_after_fused",
        lambda: processor.fit_preprocess_for_training(train, 120),
    )
    np.testing.assert_array_equal(fused.features, legacy.features)
    np.testing.assert_array_equal(fused.targets, legacy.targets)

    target_count = len(fused.targets)
    ts = train["timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64)
    bad = np.diff(ts) != 60
    width = 135
    legacy_mask, result["stages"]["gap_mask_before_convolution"] = _profile(
        "gap_mask_before_convolution",
        lambda: np.convolve(bad.astype(np.int32), np.ones(width, dtype=np.int32), mode="valid")[:target_count] == 0,
    )
    mask, result["stages"]["gap_mask_after_prefix_sum"] = _profile(
        "gap_mask_after_prefix_sum",
        lambda: contiguous_target_mask(train, lookback=120, horizon=15, target_count=target_count),
    )
    np.testing.assert_array_equal(mask, legacy_mask)

    legacy_windows, result["stages"]["windows_before_forced_copy"] = _profile(
        "windows_before_forced_copy",
        lambda: _legacy_windows(fused.features, fused.targets, 120, 8, mask),
    )
    windows, result["stages"]["windows_after_view"] = _profile(
        "windows_after_view",
        lambda: create_windows_from_features(fused.features, fused.targets, 120, 8, mask),
    )
    np.testing.assert_array_equal(windows[0], legacy_windows[0])
    np.testing.assert_array_equal(windows[1], legacy_windows[1])

    clear_fold_cache()
    folds, result["stages"]["cma_fold_setup_uncached"] = _profile(
        "cma_fold_setup_uncached",
        lambda: _build_wf_folds_standalone(config, {"btc": df}, 3, use_cache=True),
    )
    cached, result["stages"]["cma_fold_setup_repeated_cached"] = _profile(
        "cma_fold_setup_repeated_cached",
        lambda: _build_wf_folds_standalone(config, {"btc": df}, 3, use_cache=True),
    )
    assert cached is folds
    _, result["stages"]["loader_iteration"] = _profile(
        "loader_iteration",
        lambda: sum(x.numel() + y.numel() for loader, _, _ in folds for x, y in loader),
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[20_000, 150_000])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(_worker(args.data, args.worker)))
        return

    report = {
        "dataset": str(args.data), "sha256": _sha256(args.data),
        "python": sys.version, "benchmarks": [],
    }
    for rows in args.rows:
        command = [sys.executable, str(Path(__file__)), "--data", str(args.data), "--worker", str(rows)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        report["benchmarks"].append(json.loads(completed.stdout))
    for benchmark in report["benchmarks"]:
        stages = benchmark["stages"]
        benchmark["speedups"] = {
            "ingestion": stages["ingestion_before_eager_full_then_tail"]["wall_seconds"] / stages["ingestion_after_lazy_tail_pushdown"]["wall_seconds"],
            "preprocessing": stages["preprocessing_before_two_pass"]["wall_seconds"] / stages["preprocessing_after_fused"]["wall_seconds"],
            "gap_mask": stages["gap_mask_before_convolution"]["wall_seconds"] / stages["gap_mask_after_prefix_sum"]["wall_seconds"],
            "windows": stages["windows_before_forced_copy"]["wall_seconds"] / stages["windows_after_view"]["wall_seconds"],
            "repeated_cma_fold_setup": stages["cma_fold_setup_uncached"]["wall_seconds"] / stages["cma_fold_setup_repeated_cached"]["wall_seconds"],
        }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
