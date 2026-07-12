import os

import numpy as np
import polars as pl
import pytest
import torch
import logging
import subprocess
import sys
from collections import OrderedDict
from concurrent.futures import Future

import scripts.cma_optimize as cma_module
from scripts.cma_optimize import (
    CMAOptimizer, _build_wf_folds_standalone, _objective_trace_hash,
    _paired_block_ci, _train_on_fold_standalone,
)
from src.training import get_default_config
from src.inference import BNNInference
from src.models import BNN
from src.preprocessing import BitcoinPreprocessor
from src.utils.general import compute_metrics
from src.utils.general import beta_schedule


def test_candidate_worker_import_does_not_load_cma():
    command = [
        sys.executable, "-c",
        "import sys; import scripts.cma_optimize; print('cma' in sys.modules)",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == "False"


def _bars(n=6000):
    timestamp = np.arange(
        np.datetime64("2024-01-01T00:00:00"),
        np.datetime64("2024-01-01T00:00:00") + np.timedelta64(n, "m"),
        dtype="datetime64[m]",
    ).astype("datetime64[ms]")
    close = 100.0 * np.exp(np.sin(np.arange(n) / 50.0) * 0.001)
    return pl.DataFrame({
        "timestamp": timestamp, "open": close, "high": close + 0.01,
        "low": close - 0.01, "close": close, "volume": np.ones(n),
    })


def _config():
    config = get_default_config()
    config.update({
        "window_size": 20, "horizon": 5, "hidden_size": 16,
        "batch_size": 128, "learning_rate": 1e-3, "epochs": 1,
        "patience": 1, "min_epochs": 1, "target_mode": "forward_return",
        "activation": "npn", "likelihood": "gaussian", "prior_std": 0.1,
        "rho_init": -3.0, "gamma": 1.0, "threshold_sweep": [0.0],
        "fee_bps": 4.0, "eval_interval": 1, "beta_warmup_epochs": 1,
    })
    return config


def test_walk_forward_uses_actual_six_feature_shape_and_trains():
    config = _config()
    folds = _build_wf_folds_standalone(config, {"btc": _bars()}, n_folds=1)
    assert len(folds) == 1
    train, val, stats = folds[0]
    assert stats["_window_shape"] == (20, 6)
    metrics, model = _train_on_fold_standalone(
        config, train, val, stats, "cpu", None, seed=7,
    )
    assert model.num_features == 6
    assert np.isfinite(metrics["val_loss"])


def test_fold_training_seed_is_independent_of_prior_rng_consumption():
    config = _config()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    folds = _build_wf_folds_standalone(config, {"btc": _bars()}, n_folds=1)
    train, val, stats = folds[0]
    torch.manual_seed(1)
    first, _ = _train_on_fold_standalone(config, train, val, stats, "cpu", None, 19)
    torch.rand(1000)
    second, _ = _train_on_fold_standalone(config, train, val, stats, "cpu", None, 19)
    assert first == pytest.approx(second, rel=1e-6, abs=1e-8)


def test_fold_training_seed_changes_candidate_outcome():
    config = _config()
    train, val, stats = _build_wf_folds_standalone(
        config, {"btc": _bars()}, n_folds=1,
    )[0]
    first, _ = _train_on_fold_standalone(config, train, val, stats, "cpu", None, 19)
    second, _ = _train_on_fold_standalone(config, train, val, stats, "cpu", None, 20)
    assert first["train_loss"] != second["train_loss"]


def test_parquet_market_selection_is_single_stream_and_chronological(tmp_path):
    a = _bars(4000).with_columns(
        pl.lit("binance").alias("exchange"), pl.lit("BTC_USDT").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    )
    b = _bars(4000).with_columns(
        pl.lit("kraken").alias("exchange"), pl.lit("BTC_USD").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    )
    path = tmp_path / "mixed.parquet"
    pl.concat([b, a]).write_parquet(path)
    opt = CMAOptimizer(
        [str(path)], generations=1, population=4, n_folds=1,
        target_mode="forward_return",
        exchange="binance", symbol="BTC_USDT", max_rows=3000,
        held_out_frac=0.1, candidate_epochs=1,
    )
    combined = pl.concat([opt.preloaded_data["asset_0"], opt.held_out_data["asset_0"]])
    assert combined["exchange"].unique().to_list() == ["binance"]
    assert combined["symbol"].unique().to_list() == ["BTC_USDT"]
    assert combined["timestamp"].is_sorted()


def test_fixed_threshold_metrics_retain_active_trade_count():
    result = compute_metrics(
        np.array([0.2, -0.2]), np.array([0.1, -0.1]), trade_threshold=0.05,
    )
    assert result["active_trade_count"] == 2
    assert result["active_directional_accuracy"] == 1.0


def test_paired_block_ci_is_deterministic():
    values = np.linspace(-1, 1, 100)
    assert _paired_block_ci(values, 10, reps=50, seed=3) == _paired_block_ci(
        values, 10, reps=50, seed=3,
    )


def test_paired_block_ci_uses_fixed_sample_size_and_rejects_nonfinite():
    result = _paired_block_ci(np.arange(5.0), block_size=100, reps=20, seed=2)
    assert result["block_size"] == 5
    with pytest.raises(ValueError, match="finite"):
        _paired_block_ci([0.0, np.nan], block_size=1)


def test_two_epoch_kl_warmup_reaches_configured_beta():
    assert beta_schedule(
        1, 2, 100, by="epoch", schedule_type="cosine",
        warmup_ratio=1.0, max_beta=0.01,
    ) == pytest.approx(0.005)
    assert beta_schedule(
        2, 2, 100, by="epoch", schedule_type="cosine",
        warmup_ratio=1.0, max_beta=0.01,
    ) == pytest.approx(0.01)
    assert beta_schedule(
        1, 10, 100, by="step", warmup_ratio=0.0, max_beta=0.01,
    ) == pytest.approx(0.01)


def test_checkpoint_inference_matches_pytorch_pfp(tmp_path):
    torch.manual_seed(11)
    model = BNN(
        window_size=4, bnn_sizes=[6, 3, 2], prior_std=0.1,
        likelihood="gaussian", num_features=6, activation="npn", horizon_steps=5,
    )
    config = {
        "window_size": 4, "hidden_size": 6, "prior_std": 0.1,
        "likelihood": "gaussian", "num_features": 6, "activation": "npn",
        "rho_init": -3.0, "gamma": 1.0, "horizon": 5,
        "target_mode": "forward_return", "model_schema_version": 2,
    }
    path = tmp_path / "checkpoint.pt"
    torch.save({
        "config": config, "asset_stats": {},
        "model_state_dict": model.state_dict(),
    }, path)
    with pytest.warns(RuntimeWarning, match="clipping bounds"):
        loaded = BNNInference.from_checkpoint(path)
    x = torch.randn(1, 4, 6)
    with torch.inference_mode():
        expected = model.predict_with_pfp(x)
        actual = loaded.model.predict_with_pfp(x)
    torch.testing.assert_close(actual["mean"], expected["mean"])
    torch.testing.assert_close(actual["total_std"], expected["total_std"])


def test_checkpoint_restores_train_fitted_clipping_for_raw_inference(tmp_path):
    from src.preprocessing import BitcoinPreprocessor

    base = np.linspace(100.0, 101.0, 20)
    train_ohlcv = np.column_stack([base, base + .1, base - .1, base, np.ones(20)])
    preprocessor = BitcoinPreprocessor(horizon=2, target_mode="forward_return")
    preprocessor.fit_normalization_stats(train_ohlcv, window_size=4)
    clip_bounds = tuple(value.copy() for value in preprocessor._return_clip_bounds)
    model = BNN(
        window_size=4, bnn_sizes=[6, 3, 2], prior_std=.1,
        likelihood="gaussian", num_features=6,
    )
    path = tmp_path / "checkpoint.pt"
    torch.save({
        "config": {
            "window_size": 4, "hidden_size": 6, "prior_std": .1,
            "likelihood": "gaussian", "num_features": 6, "horizon": 2,
            "target_mode": "forward_return",
        },
        "asset_stats": {
            "input_stats_robust": preprocessor.input_stats,
            "return_clip_bounds": clip_bounds,
        },
        "model_state_dict": model.state_dict(),
    }, path)
    with pytest.warns(UserWarning, match="legacy Gaussian checkpoint"):
        loaded = BNNInference.from_checkpoint(path)
    for actual, expected in zip(loaded.preprocessor._return_clip_bounds, clip_bounds):
        np.testing.assert_array_equal(actual, expected)

    inference = train_ohlcv[-8:].copy()
    inference[-1, :4] *= 1000.0
    expected_x = preprocessor.preprocess_for_inference(
        inference, 4, preprocessor.input_stats
    )
    actual_x = loaded.preprocessor.preprocess_for_inference(
        inference, 4, preprocessor.input_stats
    )
    torch.testing.assert_close(actual_x, expected_x)


def test_torchscript_export_matches_analytical_pfp_contract():
    model = BNN(
        window_size=3, bnn_sizes=[5, 2], num_features=2,
        horizon_steps=7, student_t_df=4.5,
    ).eval()
    inference = BNNInference(
        model, {"return_clip_bounds": (np.zeros(5), np.ones(5))},
        BitcoinPreprocessor(horizon=7, target_mode="forward_return"),
    )
    exported = inference.to_torchscript(3, 2)
    x = torch.randn(4, 3, 2)
    expected = model.predict_with_pfp(x)
    actual = exported(x)
    keys = (
        "mean", "p_up", "p_down", "total_std", "aleatoric_var",
        "epistemic_var", "student_t_scale",
    )
    for value, key in zip(actual[:7], keys):
        torch.testing.assert_close(value, expected[key])
    torch.testing.assert_close(actual[7], expected["student_t_df"].expand_as(expected["mean"]))


def test_integrated_training_restores_weights_from_best_validation_epoch(
    monkeypatch, tmp_path,
):
    import src.training.core as core
    from torch.utils.data import TensorDataset

    observed = []

    def fake_batch_step(model, optimizer, *args, **kwargs):
        with torch.no_grad():
            next(model.parameters()).add_(1.0)
        return torch.tensor(1.0)

    def fake_evaluate(model, *args, **kwargs):
        observed.append(next(model.parameters()).detach().clone())
        first = len(observed) == 1
        return {
            "val_loss": 1.0 if first else 2.0,
            "main_correlation": 0.1 if first else -0.1,
            "directional_accuracy": 0.6 if first else 0.4,
            "long_short_edge": 0.0,
            "strategy_gross_return": 0.01 if first else -0.01,
            "strategy_fee_return": 0.0,
            "strategy_net_return": 0.01 if first else -0.01,
            "strategy_turnover": 1.0,
            "trade_coverage": 1.0,
            "strategy_threshold": 0.0,
            "active_directional_accuracy": 1.0 if first else 0.0,
            "active_trade_count": 8,
            "threshold_sweep": [],
        }

    monkeypatch.setattr(core, "_batch_train_step", fake_batch_step)
    monkeypatch.setattr(core, "evaluate_model", fake_evaluate)
    monkeypatch.chdir(tmp_path)
    x = torch.randn(8, 2, 2)
    y = torch.randn(8)
    dataset = TensorDataset(x, y)
    config = _config()
    config.update({
        "window_size": 2, "num_features": 2, "batch_size": 8,
        "epochs": 2, "min_epochs": 2, "patience": 2,
        "hidden_size": 4, "eb_enabled": False,
    })
    result = core.run_training(
        config, device="cpu", preloaded_data=(dataset, dataset, {}),
    )
    assert len(observed) == 2
    assert not torch.equal(observed[0], observed[1])
    torch.testing.assert_close(next(result["model"].parameters()), observed[0])


def test_worker_fold_cache_reuses_only_identical_preprocessing(monkeypatch):
    built = []

    def fake_build(config, data, n_folds):
        result = [object()]
        built.append(result)
        return result

    monkeypatch.setattr(cma_module, "_build_wf_folds_standalone", fake_build)
    data = {"btc": object()}
    cma_module._set_worker_preloaded_data(data, 2, reset_cache=True)
    config = _config()
    first, hit = cma_module._get_or_build_worker_folds(config, data, 2)
    second, hit_again = cma_module._get_or_build_worker_folds(config, data, 2)
    assert not hit and hit_again and first is second
    changed = dict(config, horizon=config["horizon"] + 1)
    third, changed_hit = cma_module._get_or_build_worker_folds(changed, data, 2)
    assert not changed_hit and third is not first
    assert len(built) == 2
    assert len(cma_module._WORKER_FOLD_CACHE) == 1


def test_staged_worker_data_round_trips_via_memory_mapped_ipc(tmp_path):
    first = pl.DataFrame({"timestamp": [1, 2], "close": [10.0, 11.0]})
    second = pl.DataFrame({"timestamp": [3], "close": [12.0]})
    directory = tmp_path / "worker_data"

    descriptor = cma_module._stage_worker_data(
        OrderedDict((("btc", first), ("eth", second))), str(directory),
    )
    opened = cma_module._open_worker_data(descriptor)

    assert tuple(opened) == ("btc", "eth")
    assert opened["btc"].equals(first)
    assert opened["eth"].equals(second)
    assert set(directory.iterdir()) == {
        directory / "asset_0.arrow", directory / "asset_1.arrow",
    }


def test_staged_worker_data_failure_removes_partial_directory(tmp_path):
    class BrokenFrame:
        def write_ipc(self, path, compression):
            with open(path, "wb") as file:
                file.write(b"partial")
            raise OSError("disk full")

    directory = tmp_path / "worker_data"
    with pytest.raises(OSError, match="disk full"):
        cma_module._stage_worker_data({"btc": BrokenFrame()}, str(directory))
    assert not directory.exists()


def test_worker_data_cleanup_is_idempotent(tmp_path):
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer._worker_data_dir = str(tmp_path / "worker_data")
    os.makedirs(optimizer._worker_data_dir)
    (tmp_path / "worker_data" / "asset.arrow").write_bytes(b"data")

    optimizer._cleanup_worker_data()
    optimizer._cleanup_worker_data()

    assert optimizer._worker_data_dir is None
    assert not (tmp_path / "worker_data").exists()


class _ImmediateExecutor:
    def __init__(self):
        self.calls = 0

    def submit(self, function, payload):
        self.calls += 1
        state = np.random.get_state()
        try:
            future = Future()
            future.set_result(function(payload))
            return future
        finally:
            np.random.set_state(state)


def _orchestration_optimizer(executor):
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer._executor = executor
    optimizer._candidate_cache = OrderedDict()
    optimizer._objective_trace = []
    optimizer.evaluation_count = 0
    optimizer.preloaded_data = {}
    optimizer.n_folds = 1
    optimizer.seed = 7
    optimizer.target_mode = "forward_return"
    optimizer.activation = "npn"
    optimizer.n_seeds = 1
    optimizer.candidate_epochs = 1
    optimizer.device = torch.device("cpu")
    optimizer.logger = logging.getLogger("test_cma_orchestration")
    optimizer.n_workers = 2 if executor is not None else 1
    return optimizer


def test_parallel_generation_deduplicates_and_preserves_objective_hash(monkeypatch):
    def fake_candidate(payload):
        candidate = payload[0]
        np.random.seed(int(candidate.sum()) + 123)
        return {
            "fitness": cma_module.CMA_FAILURE_PENALTY,
            "rejected": True,
            "reject_reason": f"sum={candidate.sum():.1f}",
            "error": None,
            "timing": {"total_seconds": 1.0},
        }

    monkeypatch.setattr(cma_module, "_eval_candidate_standalone", fake_candidate)
    solutions = [np.zeros(7), np.ones(7), np.zeros(7)]

    np.random.seed(99)
    sequential = _orchestration_optimizer(None)
    sequential_costs = sequential._eval_generation(solutions)
    sequential_next_random = np.random.standard_normal(4)
    np.random.seed(99)
    parallel_executor = _ImmediateExecutor()
    parallel = _orchestration_optimizer(parallel_executor)
    parallel_costs = parallel._eval_generation(solutions)
    parallel_next_random = np.random.standard_normal(4)

    assert sequential_costs == parallel_costs
    assert parallel_executor.calls == 2
    assert parallel._objective_trace[-1]["timing"]["result_cache_hit"]
    np.testing.assert_array_equal(sequential_next_random, parallel_next_random)
    assert _objective_trace_hash(sequential._objective_trace) == _objective_trace_hash(
        parallel._objective_trace
    )


def test_cma_resume_state_serializes_parent_rng(tmp_path):
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer.output_dir = str(tmp_path)
    optimizer.best_fitness = 1.0
    optimizer.best_params = np.array([0.1])
    optimizer.best_config = {"window_size": 20}
    optimizer.best_metrics = {"fitness": 1.0}
    optimizer.best_entry = {"evaluation": 1}
    optimizer.evaluation_count = 3
    np.random.seed(81)
    expected_numpy = np.random.get_state()
    expected_torch = torch.random.get_rng_state().clone()
    optimizer._save_cma_state({}, 2, 0, 1.0)
    state = optimizer._load_cma_state(tmp_path / "cma_state.pkl")
    assert state["numpy_rng_state"][0] == expected_numpy[0]
    np.testing.assert_array_equal(state["numpy_rng_state"][1], expected_numpy[1])
    torch.testing.assert_close(state["torch_rng_state"], expected_torch)


class _PartiallyFailingExecutor(_ImmediateExecutor):
    def submit(self, function, payload):
        self.calls += 1
        if self.calls == 1:
            future = Future()
            future.set_exception(RuntimeError("worker exited"))
            return future
        return super().submit(function, payload)

    def shutdown(self, wait=True):
        return None


def test_parallel_failure_fallback_preserves_parent_rng(monkeypatch):
    def fake_candidate(payload):
        np.random.seed(int(payload[0].sum()) + 500)
        return {
            "fitness": cma_module.CMA_FAILURE_PENALTY,
            "rejected": True,
            "reject_reason": "bounded-test",
            "error": None,
            "timing": {"total_seconds": 0.1},
        }

    monkeypatch.setattr(cma_module, "_eval_candidate_standalone", fake_candidate)
    np.random.seed(177)
    expected = np.random.standard_normal(4)
    np.random.seed(177)
    optimizer = _orchestration_optimizer(_PartiallyFailingExecutor())
    optimizer._eval_generation([np.zeros(7), np.ones(7)])
    np.testing.assert_array_equal(np.random.standard_normal(4), expected)


def test_auto_device_prefers_measured_faster_cpu_over_mps(monkeypatch, tmp_path):
    path = tmp_path / "bars.parquet"
    _bars(2000).write_parquet(path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    optimizer = CMAOptimizer(
        [str(path)], generations=1, population=4, n_folds=1,
        held_out_frac=0.1, max_rows=1000, candidate_epochs=1,
        device="auto", target_mode="forward_return",
    )
    assert optimizer.device.type == "cpu"


def test_auto_worker_count_uses_measured_bandwidth_cap():
    assert cma_module._resolve_worker_count("auto", 40, cpu_count=16) == 4
    assert cma_module._resolve_worker_count("auto", 4, cpu_count=16) == 4
    assert cma_module._resolve_worker_count("auto", 40, cpu_count=6) == 4
    assert cma_module._resolve_worker_count("auto", 40, cpu_count=1) == 1
    assert cma_module._resolve_worker_count(
        "auto", 16, cpu_count=16, max_rows=30_000,
        candidate_epochs=3, n_folds=2,
    ) == 1
    assert cma_module._resolve_worker_count(
        "auto", 16, cpu_count=16, max_rows=150_000,
        candidate_epochs=10, n_folds=2,
    ) == 4


def test_full_history_auto_workers_are_bounded_by_physical_ram():
    assert cma_module._resolve_worker_count(
        "auto", 40, cpu_count=16, max_rows=3_900_000,
        candidate_epochs=50, n_folds=3, total_memory_bytes=64 * 1024**3,
    ) == 12
    assert cma_module._resolve_worker_count(
        "auto", 40, cpu_count=16, max_rows=3_900_000,
        candidate_epochs=50, n_folds=3, total_memory_bytes=16 * 1024**3,
    ) == 3
    # An explicit override remains available to an operator who budgeted RAM.
    assert cma_module._resolve_worker_count(
        2, 40, cpu_count=16, max_rows=3_900_000,
        candidate_epochs=50, n_folds=3,
    ) == 2


def test_streaming_walk_forward_builder_is_lazy(monkeypatch):
    config = _config()
    events = []

    def fake_make(*args):
        events.append("build")
        return object()

    monkeypatch.setattr(cma_module, "_make_fold_from_slices_standalone", fake_make)
    monkeypatch.setattr(
        cma_module, "_release_process_memory", lambda: events.append("release")
    )
    folds = cma_module._iter_wf_folds_standalone(
        config, {"btc": list(range(10_000))}, n_folds=3,
    )
    assert events == []
    next(folds)
    assert events == ["build"]
    next(folds)
    assert events == ["build", "release", "build"]


@pytest.mark.parametrize("value", ["all", "ALL", "none", "0", 0, None])
def test_full_data_row_limit_spellings_are_unlimited(value):
    from src.cli_types import optional_positive_int

    assert optional_positive_int(value) is None


def test_row_limit_parser_accepts_positive_limits_and_rejects_negative_values():
    import argparse
    from src.cli_types import optional_positive_int

    assert optional_positive_int("150000") == 150000
    with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
        optional_positive_int("-1")


def test_explicit_worker_count_is_validated_and_population_capped():
    assert cma_module._resolve_worker_count("12", 40, cpu_count=16) == 12
    assert cma_module._resolve_worker_count(12, 4, cpu_count=16) == 4
    with pytest.raises(ValueError, match="positive or 'auto'"):
        cma_module._resolve_worker_count(-1, 40, cpu_count=16)
    with pytest.raises(ValueError, match="population must be positive"):
        cma_module._resolve_worker_count("auto", 0, cpu_count=16)


def test_forward_cma_space_uses_stable_log_scaled_parameters():
    bounds = cma_module._PARAM_BOUNDS_FOR_MODE("forward_return")
    assert "gamma" not in bounds  # undiscounted forward return does not use it
    assert bounds["learning_rate"][1] == pytest.approx(0.0035)
    assert bounds["rho_init"][1] <= -2.0
    for name in ("learning_rate", "prior_std"):
        midpoint = cma_module._decode_parameter(name, 0.5, bounds)
        low, high = bounds[name]
        assert midpoint == pytest.approx(np.sqrt(low * high))
        assert cma_module._encode_parameter(name, midpoint, bounds) == pytest.approx(0.5)


def test_forward_initialization_is_inside_bounds_not_clipped_boundary(tmp_path):
    path = tmp_path / "bars.parquet"
    _bars(2000).write_parquet(path)
    optimizer = CMAOptimizer(
        [str(path)], generations=1, population=2, n_folds=1,
        held_out_frac=0.1, max_rows=1000, candidate_epochs=1,
        device="cpu", n_workers=1, target_mode="forward_return",
    )
    assert np.all(np.asarray(optimizer.x0) > 0.0)
    assert np.all(np.asarray(optimizer.x0) < 1.0)
    config = optimizer._params_to_config(optimizer.x0)
    assert config["horizon"] == 30
    assert config["learning_rate"] == pytest.approx(0.001)
    assert config["prior_std"] == pytest.approx(0.05)


def test_failed_candidates_are_ranked_toward_finite_initialization():
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer.x0 = np.full(3, 0.5)
    optimizer.evaluation_count = 0
    optimizer._objective_trace = []
    optimizer.logger = logging.getLogger("test")
    result = {"fitness": cma_module.CMA_FAILURE_PENALTY, "rejected": True,
              "reject_reason": "nonfinite", "error": "nonfinite", "timing": {}}
    near = optimizer._record_result(1, np.full(3, 0.55), result)
    far = optimizer._record_result(2, np.ones(3), result)
    assert cma_module.CMA_FAILURE_PENALTY < near < far


def test_resume_rejects_legacy_state_before_dimension_check(tmp_path):
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer.device = torch.device("cpu")
    optimizer.target_mode = "forward_return"
    optimizer.param_names = list(
        cma_module._PARAM_BOUNDS_FOR_MODE("forward_return").keys()
    )
    legacy_es = type("LegacyState", (), {"N": len(optimizer.param_names) + 1})()

    with pytest.raises(ValueError, match="legacy CMA state"):
        optimizer.optimize(tmp_path, resume_state={"es": legacy_es})


def test_resume_rejects_incompatible_current_parameter_dimension(tmp_path):
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer.device = torch.device("cpu")
    optimizer.target_mode = "forward_return"
    optimizer.param_names = list(
        cma_module._PARAM_BOUNDS_FOR_MODE("forward_return").keys()
    )
    incompatible_es = type("CurrentState", (), {"N": len(optimizer.param_names) + 1})()

    state = {
        "state_version": 2,
        "target_mode": optimizer.target_mode,
        "param_names": optimizer.param_names,
        "es": incompatible_es,
    }
    with pytest.raises(ValueError, match="parameterization is incompatible"):
        optimizer.optimize(tmp_path, resume_state=state)


def test_production_profile_serializes_normal_candidate_rejection(monkeypatch, tmp_path):
    optimizer = CMAOptimizer.__new__(CMAOptimizer)
    optimizer.preloaded_data = {"asset": object()}
    optimizer.n_folds = 3
    optimizer.phase_timings = {}
    optimizer.asset_files = ["asset.parquet"]
    optimizer.seed = 42
    optimizer.held_out_frac = 0.1
    optimizer.data_manifest = {"asset": {"selected_rows": 150_000}}
    optimizer._n_workers_request = 1
    optimizer.n_workers = 1
    optimizer._read_config_file = lambda path: {}
    optimizer._config_to_normalized_params = lambda config: np.array([0.5])
    optimizer._build_payload = lambda params, evaluation: (params, evaluation)
    optimizer._evaluate_held_out = lambda config: pytest.fail(
        "rejected candidates must not run final held-out retraining"
    )
    rejected = {
        "fitness": cma_module.CMA_FAILURE_PENALTY,
        "rejected": True, "reject_reason": "dir_acc=0.4375", "error": None,
        "config": get_default_config(), "timing": {"total_seconds": 0.1},
    }
    monkeypatch.setattr(cma_module, "_eval_candidate_standalone", lambda payload: rejected)

    evaluation = optimizer.evaluate_config_production("fixed.json", tmp_path)

    assert evaluation["outcome"] == {
        "status": "rejected", "reject_reason": "dir_acc=0.4375",
    }
    assert evaluation["metrics"]["held_out"] is None
    assert evaluation["metrics"]["walk_forward"]["rejected"] is True
    assert "timing" not in evaluation["metrics"]["walk_forward"]
    assert (tmp_path / "evaluation.json").is_file()
