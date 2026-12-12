"""Memory-efficiency and parity tests for PyTorch precompute, whitening, shuffle, and MLX flow."""

from __future__ import annotations

import copy
import gc
import math
import tracemalloc
import weakref
from typing import Any

import numpy as np
import pytest
import torch

import bayesian_neural.engine.training as training_mod
from bayesian_neural.core import BayesianReturnModel, RunConfig, is_backend_available
from bayesian_neural.core.model import BayesianLinear
from bayesian_neural.core.weight_space import (
    _forward_layer0_moments_chunked,
    _lognormal_aleatoric_and_deriv,
)
from bayesian_neural.engine.training import _train_ranges, train_epoch, train_model
from bayesian_neural.market import (
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    prepare_data,
)


def _market(count: int = 360, seed: int = 7) -> MarketSeries:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=count)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    return MarketSeries(
        np.arange(count, dtype=np.int64) * 60_000_000_000,
        open_,
        np.maximum(open_, close) * 1.001,
        np.minimum(open_, close) * 0.999,
        close,
        np.full(count, 100.0),
    )


def test_precompute_include_squares_parity_and_chunked_path() -> None:
    torch.manual_seed(11)
    model = BayesianReturnModel(
        window_size=3,
        num_features=4,
        num_static_features=2,
        hidden_sizes=(8, 4),
    )
    train_win = torch.randn(64, 3, 4)
    train_static = torch.randn(64, 2)
    model.fit_summary_whitening(train_win, train_static)
    model.eval()

    # Non-chunked (N <= 32768)
    win_small = torch.randn(24, 3, 4)
    static_small = torch.randn(24, 2)
    pre_nosq = model.precompute_inputs(win_small, static_small, include_squares=False)
    pre_sq = model.precompute_inputs(win_small, static_small, include_squares=True)
    assert pre_nosq.flat_bounded_sq is None
    assert pre_nosq.summary_x_sq is None
    assert pre_nosq.vov_x_sq is None
    assert pre_sq.flat_bounded_sq is not None
    assert pre_sq.summary_x_sq is not None
    assert pre_sq.vov_x_sq is not None

    out_nosq = model.forward_precomputed(pre_nosq)
    out_sq = model.forward_precomputed(pre_sq)
    torch.testing.assert_close(out_nosq.mean, out_sq.mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        out_nosq.aleatoric_variance, out_sq.aleatoric_variance, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        out_nosq.epistemic_variance, out_sq.epistemic_variance, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(out_nosq.total_variance, out_sq.total_variance, atol=1e-6, rtol=1e-6)

    # slice_batch and permute handle None safely.
    idx = torch.tensor([3, 0, 7])
    sliced = pre_nosq.slice_batch(idx)
    permuted = pre_nosq.permute(idx)
    assert (
        sliced.flat_bounded_sq is None and sliced.summary_x_sq is None and sliced.vov_x_sq is None
    )
    assert (
        permuted.flat_bounded_sq is None
        and permuted.summary_x_sq is None
        and permuted.vov_x_sq is None
    )
    torch.testing.assert_close(sliced.flat_bounded, permuted.flat_bounded)

    # Chunked path (N > 32768)
    n_large = 32775
    win_large = torch.randn(n_large, 3, 4)
    static_large = torch.randn(n_large, 2)
    pre_large_nosq = model.precompute_inputs(win_large, static_large, include_squares=False)
    pre_large_sq = model.precompute_inputs(win_large, static_large, include_squares=True)
    assert pre_large_nosq.flat_bounded_sq is None
    assert pre_large_sq.flat_bounded_sq is not None
    torch.testing.assert_close(pre_large_nosq.flat_bounded, pre_large_sq.flat_bounded)
    out_l_nosq = model.forward_precomputed(pre_large_nosq.slice_batch(slice(32760, 32775)))
    out_l_sq = model.forward_precomputed(pre_large_sq.slice_batch(slice(32760, 32775)))
    torch.testing.assert_close(out_l_nosq.mean, out_l_sq.mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        out_l_nosq.total_variance, out_l_sq.total_variance, atol=1e-6, rtol=1e-6
    )


def test_chunked_fit_summary_whitening_matches_float64_reference() -> None:
    torch.manual_seed(19)
    n_rows = 16395  # > 16384 to exercise multi-chunk accumulation
    win = torch.randn(n_rows, 3, 4) * 2.5 + 0.3
    static = torch.randn(n_rows, 2) * 1.7 - 0.4
    model = BayesianReturnModel(
        window_size=3,
        num_features=4,
        num_static_features=2,
        hidden_sizes=(8, 4),
    )
    reg = 1e-3
    model.fit_summary_whitening(win, static, reg=reg)

    # Full float64 reference calculation
    with torch.no_grad():
        summary_ref = model._summary_features(
            model._skip_source(win),
            model._skip_source(static),
        ).to(dtype=torch.float64)
        mean_ref = summary_ref.mean(dim=0)
        centered = summary_ref - mean_ref.unsqueeze(0)
        cov_ref = (centered.T @ centered) / float(n_rows) + reg * torch.eye(
            centered.shape[1], dtype=torch.float64
        )
        eigvals, eigvecs = torch.linalg.eigh(cov_ref)
        whiten_ref = (eigvecs @ torch.diag(eigvals.clamp_min(reg).rsqrt()) @ eigvecs.T).to(
            dtype=torch.float32
        )
        mean_ref_f32 = mean_ref.to(dtype=torch.float32)

    torch.testing.assert_close(model.summary_mean, mean_ref_f32, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.summary_whiten, whiten_ref, atol=1e-5, rtol=1e-5)


def test_train_epoch_indexed_shuffle_matches_full_permute_gradients() -> None:
    torch.manual_seed(23)
    cfg = RunConfig(
        window_size=4,
        horizon=3,
        rv_horizons=(3, 9),
        hidden_sizes=(8, 4),
        batch_size=16,
        seed=99,
        kl_weight=0.25,
        kl_warmup_epochs=1,
        effective_sample_size=30.0,
        loss_mode="elbo_gaussian",
    )
    model_indexed = BayesianReturnModel(
        window_size=4,
        num_features=cfg.resolved_dynamic_features,
        num_static_features=cfg.resolved_static_features,
        hidden_sizes=cfg.hidden_sizes,
    )
    win = torch.randn(50, 4, cfg.resolved_dynamic_features)
    static = torch.randn(50, cfg.resolved_static_features)
    target = torch.randn(50)
    model_indexed.fit_summary_whitening(win, static)
    model_perm = copy.deepcopy(model_indexed)

    opt_indexed = torch.optim.AdamW(model_indexed.parameters(), lr=1e-2)
    opt_perm = torch.optim.AdamW(model_perm.parameters(), lr=1e-2)

    device = torch.device("cpu")
    pre_indexed = model_indexed.precompute_inputs(win, static, include_squares=False)
    pre_perm = model_perm.precompute_inputs(win, static, include_squares=True)

    # Run train_epoch (indexed shuffle)
    nll_idx, kl_idx, obj_idx = train_epoch(
        model_indexed,
        win,
        target,
        opt_indexed,
        cfg,
        epoch=2,
        device=device,
        static_inputs=static,
        shuffle=True,
        precomputed=pre_indexed,
    )

    # Reference full-epoch permute loop
    model_perm.train()
    gen = torch.Generator()
    gen.manual_seed(int(cfg.seed) + 1_000_003 * 2)
    perm = torch.randperm(len(target), generator=gen).to(device)
    perm_pre = pre_perm.permute(perm)
    perm_target = target.index_select(0, perm).contiguous()
    beta = 0.25
    nll_ref = 0.0
    kl_ref = 0.0
    obj_ref = 0.0
    for start, end in _train_ranges(len(target), cfg.batch_size):
        opt_perm.zero_grad(set_to_none=True)
        out = model_perm.forward_precomputed(perm_pre.slice_batch(slice(start, end)))
        batch_nll = training_mod._compute_batch_data_loss(out, perm_target[start:end], cfg)
        kl = training_mod._model_kl_divergence(model_perm, cfg)
        loss = batch_nll + beta * kl / 30.0
        loss.backward()
        training_mod._clip_gradients(model_perm, cfg.gradient_clip)
        opt_perm.step()
        w = (end - start) / len(target)
        nll_ref += float(batch_nll.detach().item()) * w
        kl_ref += float(kl.detach().item()) * w
        obj_ref += float(loss.detach().item()) * w

    assert nll_idx == pytest.approx(nll_ref, abs=1e-6, rel=1e-5)
    assert kl_idx == pytest.approx(kl_ref, abs=1e-6, rel=1e-5)
    assert obj_idx == pytest.approx(obj_ref, abs=1e-6, rel=1e-5)

    for (name_a, param_a), (name_b, param_b) in zip(
        model_indexed.named_parameters(), model_perm.named_parameters(), strict=True
    ):
        assert name_a == name_b
        torch.testing.assert_close(param_a, param_b, atol=1e-6, rtol=1e-5)
        if param_a.grad is not None or param_b.grad is not None:
            assert param_a.grad is not None and param_b.grad is not None
            torch.testing.assert_close(param_a.grad, param_b.grad, atol=1e-6, rtol=1e-5)


def test_mlx_training_skips_pytorch_precompute_and_predict_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_backend_available("mlx"):
        pytest.skip("MLX backend is unavailable")

    market = _market(360, seed=13)
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=32,
        init_method="random",
    )
    data = prepare_data(market, cfg)

    def _forbid_precompute(*args, **kwargs):
        raise AssertionError("BayesianReturnModel.precompute_inputs should not be called on MLX")

    def _forbid_predict_split(*args, **kwargs):
        raise AssertionError("predict_split should not be called when MLX returns predictions")

    monkeypatch.setattr(BayesianReturnModel, "precompute_inputs", _forbid_precompute)
    monkeypatch.setattr(training_mod, "predict_split", _forbid_predict_split)

    res = train_model(cfg, data, close=market.close, backend="mlx")
    assert res.best_epoch >= 1
    assert math.isfinite(res.validation.metrics["predictive_nll_normalized"])
    assert math.isfinite(res.test.metrics["predictive_nll_normalized"])


def test_weight_space_chunked_layer0_and_gh_parity() -> None:
    torch.manual_seed(31)
    n_rows = 16400  # > 16384 chunk threshold
    layer = BayesianLinear(8, 4, prior_std=0.1, rho_init=-3.0)
    x = torch.randn(n_rows, 8)
    x_sq = x.square()

    ref_m, ref_v = layer.forward_moments(x, None, input_sq=x_sq)
    chk_m, chk_v = _forward_layer0_moments_chunked(layer, x, None)
    torch.testing.assert_close(chk_m, ref_m, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(chk_v, ref_v, atol=1e-6, rtol=1e-6)

    rm = torch.randn(n_rows)
    rv = torch.rand(n_rows) + 0.05
    ale_chunk, d_ale_chunk = _lognormal_aleatoric_and_deriv(rm, rv, variance_floor=1e-4)
    ale_part1, d_ale_part1 = _lognormal_aleatoric_and_deriv(
        rm[:16384], rv[:16384], variance_floor=1e-4
    )
    ale_part2, d_ale_part2 = _lognormal_aleatoric_and_deriv(
        rm[16384:], rv[16384:], variance_floor=1e-4
    )
    torch.testing.assert_close(ale_chunk[:16384], ale_part1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ale_chunk[16384:], ale_part2, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(d_ale_chunk[:16384], d_ale_part1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(d_ale_chunk[16384:], d_ale_part2, atol=1e-12, rtol=1e-12)


def _synthetic_large_prepared_data(
    *,
    n_train: int,
    n_val: int,
    n_test: int,
    window_size: int = 16,
    num_features: int = 6,
    num_static: int = 2,
    seed: int = 51,
) -> PreparedData:
    rng = np.random.default_rng(seed)

    def _split(count: int, offset: int) -> ExampleSplit:
        win = rng.normal(0.4, 1.5, size=(count, window_size, num_features)).astype(np.float32)
        st = rng.normal(-0.2, 1.2, size=(count, num_static)).astype(np.float32)
        tgt = (0.25 * win[:, -1, 0] + rng.normal(0.0, 0.3, size=(count,))).astype(np.float32)
        start_bar = np.arange(offset, offset + count, dtype=np.int64)
        end_bar = start_bar + window_size
        target_end_bar = end_bar + 1
        end_time_ns = (end_bar + 1) * 60_000_000_000
        return ExampleSplit(
            inputs=win,
            targets=tgt,
            start_bar=start_bar,
            end_bar=end_bar,
            target_end_bar=target_end_bar,
            end_time_ns=end_time_ns,
            static_inputs=st,
        )

    tr = _split(n_train, 0)
    va = _split(n_val, n_train + window_size + 10)
    te = _split(n_test, n_train + n_val + 2 * (window_size + 10))
    norm = Normalizer(
        feature_center=np.full(num_features, 0.4, dtype=np.float32),
        feature_scale=np.full(num_features, 1.5, dtype=np.float32),
        target_scale=0.5,
        target_center=0.0,
        static_center=np.full(num_static, -0.2, dtype=np.float32),
        static_scale=np.full(num_static, 1.2, dtype=np.float32),
    )
    return PreparedData(
        train=tr,
        validation=va,
        test=te,
        normalizer=norm,
        expected_interval_ns=60_000_000_000,
    )


def test_mlx_random_streams_bounded_chunks_without_full_split_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_backend_available("mlx"):
        pytest.skip("MLX backend is unavailable")

    data = _synthetic_large_prepared_data(
        n_train=17000,
        n_val=17000,
        n_test=17000,
        window_size=6,
        num_features=6,
        num_static=2,
        seed=61,
    )
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=512,
        init_method="random",
        selection_val_tail_fraction=0.5,
        seed=7,
    )

    def _forbid_normalized_tensors(*args, **kwargs):
        raise AssertionError("_normalized_tensors must not be called for MLX init_method='random'")

    monkeypatch.setattr(training_mod, "_normalized_tensors", _forbid_normalized_tensors)

    orig_norm_in = Normalizer.normalize_inputs
    orig_norm_st = Normalizer.normalize_static
    in_sizes: list[int] = []
    st_sizes: list[int] = []

    def _spy_norm_in(
        self: Normalizer, inputs: np.ndarray, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        in_sizes.append(int(inputs.shape[0]))
        return orig_norm_in(self, inputs, out=out)

    def _spy_norm_st(
        self: Normalizer, static_inputs: np.ndarray, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        st_sizes.append(int(static_inputs.shape[0]))
        return orig_norm_st(self, static_inputs, out=out)

    monkeypatch.setattr(Normalizer, "normalize_inputs", _spy_norm_in)
    monkeypatch.setattr(Normalizer, "normalize_static", _spy_norm_st)

    res = train_model(cfg, data, backend="mlx")
    assert res.best_epoch >= 1
    assert math.isfinite(res.validation.metrics["predictive_nll_normalized"])
    assert math.isfinite(res.test.metrics["predictive_nll_normalized"])
    assert in_sizes and max(in_sizes) <= 16384
    assert st_sizes and max(st_sizes) <= 16384
    assert len(in_sizes) >= 7  # 2x train (whiten+pre) + sel + val(2) + test(2)


def test_mlx_wsp2_streams_without_normalized_tensors_and_reduces_tracemalloc_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_backend_available("mlx"):
        pytest.skip("MLX backend is unavailable")

    data = _synthetic_large_prepared_data(
        n_train=17000,
        n_val=17000,
        n_test=17000,
        window_size=16,
        num_features=6,
        num_static=2,
        seed=71,
    )
    cfg = RunConfig(
        window_size=16,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=512,
        init_method="wsp2",
        selection_val_tail_fraction=0.5,
        seed=11,
    )

    orig_norm_tensors = training_mod._normalized_tensors
    orig_norm_in = Normalizer.normalize_inputs
    orig_norm_st = Normalizer.normalize_static

    def _forbid_normalized_tensors(*args, **kwargs):
        raise AssertionError("_normalized_tensors must not be called for MLX init_method='wsp2'")

    in_chunk_sizes: list[int] = []
    st_chunk_sizes: list[int] = []

    def _spy_norm_in(
        self: Normalizer, inputs: np.ndarray, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        in_chunk_sizes.append(int(inputs.shape[0]))
        return orig_norm_in(self, inputs, out=out)

    def _spy_norm_st(
        self: Normalizer, static_inputs: np.ndarray, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        st_chunk_sizes.append(int(static_inputs.shape[0]))
        return orig_norm_st(self, static_inputs, out=out)

    monkeypatch.setattr(training_mod, "_normalized_tensors", _forbid_normalized_tensors)
    monkeypatch.setattr(Normalizer, "normalize_inputs", _spy_norm_in)
    monkeypatch.setattr(Normalizer, "normalize_static", _spy_norm_st)

    gc.collect()
    tracemalloc.start()
    try:
        res = train_model(cfg, data, backend="mlx")
        _, peak_wsp2 = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.best_epoch >= 1
    assert math.isfinite(res.validation.metrics["predictive_nll_normalized"])
    assert math.isfinite(res.test.metrics["predictive_nll_normalized"])
    assert in_chunk_sizes and max(in_chunk_sizes) <= 16384
    assert st_chunk_sizes and max(st_chunk_sizes) <= 16384

    # Measure baseline peak when simultaneously holding normalized train/val/test splits
    gc.collect()
    tracemalloc.start()
    try:
        sim_tr = orig_norm_tensors(data.train, data)
        sim_va = orig_norm_tensors(data.validation, data)
        sim_te = orig_norm_tensors(data.test, data)
        _, peak_simultaneous = tracemalloc.get_traced_memory()
        del sim_tr, sim_va, sim_te
    finally:
        tracemalloc.stop()

    assert peak_wsp2 < peak_simultaneous


def test_mlx_wsp2_falls_back_cleanly_when_compile_lacks_streaming_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_backend_available("mlx"):
        pytest.skip("MLX backend is unavailable")

    data = _synthetic_large_prepared_data(
        n_train=128,
        n_val=64,
        n_test=64,
        window_size=6,
        num_features=6,
        num_static=2,
        seed=73,
    )
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=32,
        init_method="wsp2",
        seed=13,
    )

    orig_compile = training_mod.compile_analytical_weights
    orig_norm_tensors = training_mod._normalized_tensors
    norm_calls: list[int] = []
    train_win_refs: list[weakref.ref[torch.Tensor]] = []

    def _legacy_compile(
        window_x,
        y,
        static_x=None,
        *,
        config=None,
        hidden_sizes=(64, 32),
        method="wsp2",
        use_swim=True,
        num_static_features=None,
    ):
        return orig_compile(
            window_x,
            y,
            static_x,
            config=config,
            hidden_sizes=hidden_sizes,
            method=method,
            use_swim=use_swim,
            num_static_features=num_static_features,
        )

    def _spy_norm_tensors(split, prep_data):
        norm_calls.append(len(split))
        win, st, tgt = orig_norm_tensors(split, prep_data)
        train_win_refs.append(weakref.ref(win))
        return win, st, tgt

    orig_mlx_loop = training_mod._train_mlx_loop

    def _spy_mlx_loop(*args, **kwargs):
        gc.collect()
        assert train_win_refs and train_win_refs[0]() is None
        return orig_mlx_loop(*args, **kwargs)

    monkeypatch.setattr(training_mod, "compile_analytical_weights", _legacy_compile)
    monkeypatch.setattr(training_mod, "_normalized_tensors", _spy_norm_tensors)
    monkeypatch.setattr(training_mod, "_train_mlx_loop", _spy_mlx_loop)

    res = train_model(cfg, data, backend="mlx")
    assert res.best_epoch >= 1
    assert norm_calls == [len(data.train)]


def test_pytorch_flow_releases_intermediates_before_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _synthetic_large_prepared_data(
        n_train=1024,
        n_val=256,
        n_test=256,
        window_size=8,
        num_features=6,
        num_static=2,
        seed=81,
    )
    cfg = RunConfig(
        window_size=8,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=128,
        init_method="random",
        seed=5,
    )

    orig_norm_tensors = training_mod._normalized_tensors
    orig_train_epoch = training_mod.train_epoch
    orig_predict_split = training_mod.predict_split

    train_win_refs: list[weakref.ref[torch.Tensor]] = []
    pre_refs: list[weakref.ref[Any]] = []
    orig_precompute = BayesianReturnModel.precompute_inputs

    def _spy_norm_tensors(split, prep_data):
        win, st, tgt = orig_norm_tensors(split, prep_data)
        if len(split) == len(data.train):
            train_win_refs.append(weakref.ref(win))
        return win, st, tgt

    def _spy_precompute(self, *args, **kwargs):
        pre = orig_precompute(self, *args, **kwargs)
        pre_refs.append(weakref.ref(pre.flat_bounded))
        return pre

    def _spy_train_epoch(*args, **kwargs):
        gc.collect()
        assert train_win_refs and train_win_refs[0]() is None
        return orig_train_epoch(*args, **kwargs)

    predict_calls = 0

    def _spy_predict_split(*args, **kwargs):
        nonlocal predict_calls
        predict_calls += 1
        if predict_calls == 2:  # test split evaluation
            gc.collect()
            assert all(ref() is None for ref in pre_refs)
        return orig_predict_split(*args, **kwargs)

    monkeypatch.setattr(training_mod, "_normalized_tensors", _spy_norm_tensors)
    monkeypatch.setattr(BayesianReturnModel, "precompute_inputs", _spy_precompute)
    monkeypatch.setattr(training_mod, "train_epoch", _spy_train_epoch)
    monkeypatch.setattr(training_mod, "predict_split", _spy_predict_split)

    res = train_model(cfg, data, backend="torch")
    assert res.best_epoch >= 1
    assert predict_calls == 2
