"""Training, breakdown, and PFP-vs-MC inference benchmark for the analytical BNN."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bayesian_neural.core import (  # noqa: E402
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianLinear,
    BayesianReturnModel,
    RunConfig,
)
from bayesian_neural.core.backend import (  # noqa: E402
    BackendUnavailableError,
    resolve_backend,
)
from bayesian_neural.engine import (  # noqa: E402
    build_model,
    kl_weight_for_epoch,
    lr_for_epoch,
    train_epoch,
    train_model,
)
from bayesian_neural.engine.training import (  # noqa: E402
    _EB_BURNIN_EPOCHS,
    _SHUFFLE_EPOCH_STRIDE,
    _normalized_tensors,
    _optimizer,
)
from bayesian_neural.market import MarketSeries, prepare_data  # noqa: E402

_DEFAULT_EPOCH_BARS = 150_000
_DEFAULT_FULL_BARS = 150_000
_DEFAULT_INFER_ROWS = 4_096
_DEFAULT_BATCH_SIZES = (1, 16, 256, 4096)


def synthetic_market(bars: int) -> MarketSeries:
    rng = np.random.default_rng(0)
    vol_regime = 0.001 + 0.002 * (0.5 + 0.5 * np.sin(np.arange(bars) / 500.0))
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol_regime, bars)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, bars)))
    volume = np.exp(rng.normal(7.0, 0.5, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def bench_config(profile: str = "default", **overrides: Any) -> RunConfig:
    if profile == "canonical27":
        cfg_path = REPO_ROOT / "config.canonical_vol.json"
        raw = json.loads(cfg_path.read_text())
        raw.update(
            {
                "epochs": 3,
                "min_epochs": 2,
                "patience": 3,
                "device": "cpu",
                "num_threads": 0,
            }
        )
        raw.update(overrides)
        return RunConfig.from_dict(raw)
    if profile != "default":
        raise ValueError(f"Unsupported profile {profile!r}; expected 'default' or 'canonical27'")
    values: dict[str, Any] = {
        "window_size": 61,
        "horizon": 15,
        "target_mode": "log_realized_volatility",
        "batch_size": 256,
        "epochs": 3,
        "min_epochs": 2,
        "patience": 3,
        "device": "cpu",
        "num_threads": 0,
    }
    values.update(overrides)
    return RunConfig(**values)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error


def peak_rss_gb() -> float:
    divisor = 1e9 if sys.platform == "darwin" else 1e6
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def _parse_batch_sizes(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--batch-sizes cannot be empty")
    sizes = tuple(int(p) for p in parts)
    if any(b <= 0 for b in sizes):
        raise ValueError(f"--batch-sizes must be positive integers, got {sizes}")
    return sizes


def _time_fn_ms(fn: Any, *, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples = np.empty(iters, dtype=np.float64)
    for idx in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        samples[idx] = (time.perf_counter_ns() - t0) / 1e6
    return {
        "p50_ms": round(float(np.percentile(samples, 50)), 5),
        "p95_ms": round(float(np.percentile(samples, 95)), 5),
        "min_ms": round(float(np.min(samples)), 5),
        "mean_ms": round(float(np.mean(samples)), 5),
    }


def _resolve_exec_backend(requested: str) -> str:
    resolved = resolve_backend(requested)
    if resolved == "mlx":
        try:
            from bayesian_neural.core import mlx_backend  # type: ignore[attr-defined]  # noqa: F401
        except Exception as exc:
            if requested == "auto":
                return "torch"
            raise BackendUnavailableError(
                "MLX runtime is present, but mlx_backend module is not installed in this checkout"
            ) from exc
    return resolved


@torch.no_grad()
def _mc_sample_forward(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    samples: int,
    static_inputs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential Monte-Carlo weight-sampling baseline for speed comparison."""
    pre = model.precompute_inputs(inputs, static_inputs)
    flat = pre.flat_bounded
    summary_x = pre.summary_x
    vov_x = pre.vov_x
    means = []
    aleatorics = []
    for _ in range(samples):
        h = flat
        for idx, module in enumerate(model.bnn_layers):
            layer = cast(BayesianLinear, module)
            w_std, b_std = layer.posterior_std()
            w = layer.weight_mu + w_std * torch.randn_like(layer.weight_mu)
            b = layer.bias_mu + b_std * torch.randn_like(layer.bias_mu)
            h = F.linear(h, w, b)
            if idx < len(model.bnn_layers) - 1:
                h = model.activation(h)
        if model.summary_skip is not None and summary_x is not None:
            s_layer = model.summary_skip
            sw_std, sb_std = s_layer.posterior_std()
            sw = s_layer.weight_mu + sw_std * torch.randn_like(s_layer.weight_mu)
            sb = s_layer.bias_mu + sb_std * torch.randn_like(s_layer.bias_mu)
            h = h + F.linear(summary_x, sw, sb)
        var_shift: Any = 0.0
        if model.vov_head is not None and vov_x is not None:
            v_layer = model.vov_head
            vw_std, vb_std = v_layer.posterior_std()
            vw = v_layer.weight_mu + vw_std * torch.randn_like(v_layer.weight_mu)
            vb = v_layer.bias_mu + vb_std * torch.randn_like(v_layer.bias_mu)
            var_shift = F.linear(vov_x, vw, vb).squeeze(-1)
        means.append(h[:, 0])
        log_var = LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * torch.sigmoid(h[:, 1] + var_shift)
        aleatorics.append(model.variance_floor + torch.exp(log_var))
    stacked_means = torch.stack(means, dim=0)
    stacked_ale = torch.stack(aleatorics, dim=0)
    return stacked_means.mean(dim=0), stacked_ale.mean(dim=0) + stacked_means.var(
        dim=0, unbiased=False
    )


def run_epoch(
    *,
    profile: str = "default",
    backend: str = "auto",
) -> dict[str, Any]:
    resolved = _resolve_exec_backend(backend)
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_EPOCH_BARS)
    config = bench_config(profile, epochs=1, min_epochs=1)
    prepared = prepare_data(synthetic_market(bars), config)
    inputs, static_inputs, target = _normalized_tensors(prepared.train, prepared)
    model = build_model(config)
    model.fit_summary_whitening(inputs, static_inputs)

    if resolved == "native":
        from bayesian_neural.core.native_backend import NativePfpTrainer

        trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=config.batch_size * 2)
        try:
            win_np = np.ascontiguousarray(inputs.numpy(), dtype=np.float32)
            stat_np = (
                None
                if static_inputs is None
                else np.ascontiguousarray(static_inputs.numpy(), dtype=np.float32)
            )
            tgt_np = np.ascontiguousarray(target.numpy(), dtype=np.float32)
            fb, sx, vx = trainer.engine.precompute_inputs(win_np, stat_np)
            n_rows = len(tgt_np)
            gen = torch.Generator().manual_seed(int(config.seed) + _SHUFFLE_EPOCH_STRIDE)
            perm = torch.randperm(n_rows, generator=gen).numpy().astype(np.int32)
            beta = kl_weight_for_epoch(config, 1)
            kl_scale = beta / float(max(1, n_rows))
            start = time.perf_counter()
            trainer.train_epoch(
                fb,
                sx,
                vx,
                tgt_np,
                batch_size=config.batch_size,
                permutation=perm,
                loss_mode=config.loss_mode,
                student_t_df=config.student_t_df,
                kl_scale=kl_scale,
                lr=lr_for_epoch(config, 1),
                skip_mu_lr_scale=3.0,
                rho_lr_scale=2.0,
                grad_clip=config.gradient_clip,
            )
            elapsed = time.perf_counter() - start
        finally:
            trainer.close()
    elif resolved == "mlx":
        from bayesian_neural.core.mlx_backend import MlxModelConfig, train_mlx

        win_tr = np.ascontiguousarray(inputs.numpy(), dtype=np.float32)
        stat_tr = (
            None
            if static_inputs is None
            else np.ascontiguousarray(static_inputs.numpy(), dtype=np.float32)
        )
        tgt_tr = np.ascontiguousarray(target.numpy(), dtype=np.float32)
        mlx_cfg = MlxModelConfig.from_run_config(config)
        res_mlx = train_mlx(
            train_win=win_tr,
            train_static=stat_tr,
            train_target=tgt_tr,
            val_win=win_tr[: max(32, min(512, len(win_tr)))],
            val_static=None if stat_tr is None else stat_tr[: max(32, min(512, len(stat_tr)))],
            val_target=tgt_tr[: max(32, min(512, len(tgt_tr)))],
            test_win=win_tr[:32],
            test_static=None if stat_tr is None else stat_tr[:32],
            test_target=tgt_tr[:32],
            config=mlx_cfg,
            horizon=config.horizon,
            batch_size=config.batch_size,
            epochs=1,
            min_epochs=1,
            patience=1,
            learning_rate=config.learning_rate,
            seed=config.seed,
            device="auto",
        )
        elapsed = float(res_mlx.train_seconds)
    else:
        optimizer = _optimizer(model, config)
        precomputed = model.precompute_inputs(inputs, static_inputs)
        start = time.perf_counter()
        train_epoch(
            model,
            inputs,
            target,
            optimizer,
            config,
            1,
            torch.device("cpu"),
            static_inputs=static_inputs,
            shuffle=True,
            precomputed=precomputed,
        )
        elapsed = time.perf_counter() - start

    return {
        "mode": "epoch",
        "profile": profile,
        "backend": resolved,
        "epoch_s": round(elapsed, 4),
        "train_examples": len(inputs),
        "rows_per_s": round(len(inputs) / max(elapsed, math.ulp(0.0)), 1),
        "rss_peak_gb": round(peak_rss_gb(), 3),
    }


def run_full(
    *,
    profile: str = "default",
    backend: str = "auto",
) -> dict[str, Any]:
    resolved = _resolve_exec_backend(backend)
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_FULL_BARS)
    config = bench_config(profile)
    market = synthetic_market(bars)
    prepared = prepare_data(market, config)

    if resolved == "native":
        from bayesian_neural.core.native_backend import NativePfpTrainer

        start = time.perf_counter()
        win_tr = np.ascontiguousarray(
            prepared.normalizer.normalize_inputs(prepared.train.inputs), dtype=np.float32
        )
        stat_tr = (
            np.ascontiguousarray(
                prepared.normalizer.normalize_static(prepared.train.static_inputs), dtype=np.float32
            )
            if prepared.train.static_inputs is not None
            and prepared.train.static_inputs.shape[1] > 0
            else None
        )
        y_tr = np.ascontiguousarray(
            prepared.normalizer.normalize_targets(prepared.train.targets), dtype=np.float32
        )
        win_val = np.ascontiguousarray(
            prepared.normalizer.normalize_inputs(prepared.validation.inputs), dtype=np.float32
        )
        stat_val = (
            np.ascontiguousarray(
                prepared.normalizer.normalize_static(prepared.validation.static_inputs),
                dtype=np.float32,
            )
            if prepared.validation.static_inputs is not None
            and prepared.validation.static_inputs.shape[1] > 0
            else None
        )
        y_val = np.ascontiguousarray(
            prepared.normalizer.normalize_targets(prepared.validation.targets), dtype=np.float32
        )

        torch.manual_seed(config.seed)
        model = build_model(config)
        model.fit_summary_whitening(
            torch.from_numpy(win_tr),
            None if stat_tr is None else torch.from_numpy(stat_tr),
        )
        trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=config.batch_size * 2)
        try:
            fb, sx, vx = trainer.engine.precompute_inputs(win_tr, stat_tr)
            val_fb, val_sx, val_vx = trainer.engine.precompute_inputs(win_val, stat_val)
            n_rows = len(y_tr)
            best_val = float("inf")
            best_epoch = 0
            best_snap = None
            log2pi = math.log(2.0 * math.pi)
            for ep in range(1, config.epochs + 1):
                gen = torch.Generator().manual_seed(int(config.seed) + _SHUFFLE_EPOCH_STRIDE * ep)
                perm = torch.randperm(n_rows, generator=gen).numpy().astype(np.int32)
                beta = kl_weight_for_epoch(config, ep)
                trainer.train_epoch(
                    fb,
                    sx,
                    vx,
                    y_tr,
                    batch_size=config.batch_size,
                    permutation=perm,
                    loss_mode=config.loss_mode,
                    student_t_df=config.student_t_df,
                    kl_scale=beta / float(max(1, n_rows)),
                    lr=lr_for_epoch(config, ep),
                    skip_mu_lr_scale=3.0,
                    rho_lr_scale=2.0,
                    grad_clip=config.gradient_clip,
                )
                if config.eb_enabled and ep >= _EB_BURNIN_EPOCHS:
                    trainer.eb_update(beta=max(beta, 0.05))
                trainer.sync_to_engine()
                vp = trainer.engine.predict_precomputed(val_fb, val_sx, val_vx)
                var = np.maximum(vp.total_variance.astype(np.float64), 1e-12)
                vnll = float(np.mean(0.5 * (log2pi + np.log(var) + (y_val - vp.mean) ** 2 / var)))
                if ep >= config.min_epochs and vnll < best_val:
                    best_val = vnll
                    best_epoch = ep
                    best_snap = trainer.snapshot_weights()
            if best_snap is not None:
                trainer.restore_weights(best_snap, sync_engine=True)
        finally:
            trainer.close()
        total_s = time.perf_counter() - start
        return {
            "mode": "full",
            "profile": profile,
            "backend": resolved,
            "total_s": round(total_s, 4),
            "duration_seconds": round(total_s, 4),
            "best_epoch": best_epoch,
            "train_examples": len(prepared.train),
            "validation_examples": len(prepared.validation),
            "rss_peak_gb": round(peak_rss_gb(), 3),
        }

    start = time.perf_counter()
    result = train_model(
        config,
        prepared,
        close=market.close,
        backend="mlx" if resolved == "mlx" else "torch",
    )
    return {
        "mode": "full",
        "profile": profile,
        "backend": resolved,
        "total_s": round(time.perf_counter() - start, 4),
        "duration_seconds": round(result.duration_seconds, 4),
        "best_epoch": result.best_epoch,
        "train_examples": len(prepared.train),
        "validation_examples": len(prepared.validation),
        "rss_peak_gb": round(peak_rss_gb(), 3),
    }


def _bench_inference_batch(
    model: BayesianReturnModel,
    backend: str,
    rows: int,
    *,
    include_mc: bool,
) -> dict[str, Any]:
    num_static = model.num_static_features
    rng = np.random.default_rng(2026)
    win_np = np.ascontiguousarray(
        rng.normal(0.0, 1.0, size=(rows, model.window_size, model.num_features)),
        dtype=np.float32,
    )
    stat_np = (
        np.ascontiguousarray(rng.normal(0.0, 1.0, size=(rows, num_static)), dtype=np.float32)
        if num_static > 0
        else None
    )
    win_t = torch.from_numpy(win_np)
    stat_t = None if stat_np is None else torch.from_numpy(stat_np)

    iters = 500 if rows <= 16 else (100 if rows <= 256 else 20)
    warmup = 30 if rows <= 16 else (10 if rows <= 256 else 3)

    entry: dict[str, Any] = {"rows": rows, "backend": backend}
    if backend == "native":
        from bayesian_neural.core.native_backend import NativePfpEngine

        engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=rows)
        try:
            om = np.empty(rows, dtype=np.float32)
            oa = np.empty(rows, dtype=np.float32)
            oe = np.empty(rows, dtype=np.float32)
            ot = np.empty(rows, dtype=np.float32)
            zero_alloc = _time_fn_ms(
                lambda: engine.predict_into(
                    win_np,
                    stat_np,
                    out_mean=om,
                    out_aleatoric=oa,
                    out_epistemic=oe,
                    out_total=ot,
                ),
                warmup=warmup,
                iters=iters,
            )
            numpy_stats = _time_fn_ms(
                lambda: engine.predict_numpy(win_np, stat_np),
                warmup=warmup,
                iters=iters,
            )
            pfp_s = zero_alloc["p50_ms"] / 1000.0
            entry["pfp_seconds"] = round(pfp_s, 6)
            entry["zero_alloc"] = {
                **zero_alloc,
                "rows_per_s": round(rows / max(pfp_s, math.ulp(0.0)), 1),
            }
            entry["numpy"] = {
                **numpy_stats,
                "rows_per_s": round(rows / max(numpy_stats["p50_ms"] / 1000.0, math.ulp(0.0)), 1),
            }
        finally:
            engine.close()
    elif backend == "mlx":
        import mlx.core as mx

        from bayesian_neural.core.mlx_backend import MlxBNN, MlxModelConfig

        mlx_cfg = MlxModelConfig(
            window_size=model.window_size,
            num_features=model.num_features,
            num_static_features=model.num_static_features,
            hidden_sizes=model.hidden_sizes,
            use_summary_skip=model.use_summary_skip,
            stein_alpha=model.stein_alpha,
            input_leak=model.input_leak,
            std_floor=model.std_floor,
            variance_floor=model.variance_floor,
        )
        mlx_model = MlxBNN(mlx_cfg, seed=2026)
        mlx_model.load_state_dict(model.state_dict())

        def _run_mlx_infer() -> None:
            out_mx = mlx_model.predict(win_np, stat_np, device="auto", compiled=True)
            mx.eval(out_mx.mean, out_mx.total_variance)

        mlx_stats = _time_fn_ms(_run_mlx_infer, warmup=warmup, iters=iters)
        pfp_s = mlx_stats["p50_ms"] / 1000.0
        entry["pfp_seconds"] = round(pfp_s, 6)
        entry["mlx"] = {
            **mlx_stats,
            "rows_per_s": round(rows / max(pfp_s, math.ulp(0.0)), 1),
        }
    else:
        with torch.inference_mode():
            pt_stats = _time_fn_ms(
                lambda: model(win_t, stat_t),
                warmup=warmup,
                iters=iters,
            )
        pfp_s = pt_stats["p50_ms"] / 1000.0
        entry["pfp_seconds"] = round(pfp_s, 6)
        entry["torch"] = {
            **pt_stats,
            "rows_per_s": round(rows / max(pfp_s, math.ulp(0.0)), 1),
        }

    if include_mc:
        mc_reps = 5 if rows >= 1024 else 10
        with torch.no_grad():
            _mc_sample_forward(
                model,
                win_t[: min(64, rows)],
                5,
                None if stat_t is None else stat_t[: min(64, rows)],
            )
            t1 = time.perf_counter()
            for _ in range(mc_reps):
                _mc_sample_forward(model, win_t, 20, stat_t)
            mc20_s = (time.perf_counter() - t1) / mc_reps
            t2 = time.perf_counter()
            _mc_sample_forward(model, win_t, 50, stat_t)
            mc50_s = time.perf_counter() - t2
        entry["mc20_seconds"] = round(mc20_s, 5)
        entry["mc50_seconds"] = round(mc50_s, 5)
        entry["speedup_vs_mc20"] = round(mc20_s / max(entry["pfp_seconds"], math.ulp(0.0)), 2)
        entry["speedup_vs_mc50"] = round(mc50_s / max(entry["pfp_seconds"], math.ulp(0.0)), 2)
    return entry


def run_inference(
    *,
    profile: str = "default",
    backend: str = "auto",
    batch_sizes: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    resolved = _resolve_exec_backend(backend)
    config = bench_config(profile)
    torch.manual_seed(42)
    model = build_model(config).eval()
    with torch.no_grad():
        stat_w = (
            torch.randn(256, config.resolved_static_features)
            if config.resolved_static_features > 0
            else None
        )
        model.fit_summary_whitening(
            torch.randn(256, config.window_size, config.resolved_dynamic_features),
            stat_w,
        )

    if batch_sizes is None and profile == "default":
        rows = _env_int("SPEED_BENCH_INFER_ROWS", _DEFAULT_INFER_ROWS)
        res = _bench_inference_batch(model, resolved, rows, include_mc=True)
        return {
            "mode": "inference",
            "profile": profile,
            "backend": resolved,
            **res,
        }

    batches = _DEFAULT_BATCH_SIZES if batch_sizes is None else batch_sizes
    per_batch = {
        str(b): _bench_inference_batch(model, resolved, b, include_mc=(b == batches[-1]))
        for b in batches
    }
    return {
        "mode": "inference",
        "profile": profile,
        "backend": resolved,
        "batches": per_batch,
    }


def run_breakdown(
    *,
    profile: str = "canonical27",
    backend: str = "auto",
    batch_sizes: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    resolved = _resolve_exec_backend(backend)
    bars = _env_int("SPEED_BENCH_BARS", 40_000)
    config = bench_config(profile, epochs=2, min_epochs=1)
    batches = _DEFAULT_BATCH_SIZES if batch_sizes is None else batch_sizes

    t_prep0 = time.perf_counter()
    prepared = prepare_data(synthetic_market(bars), config)
    win_tr = np.ascontiguousarray(
        prepared.normalizer.normalize_inputs(prepared.train.inputs), dtype=np.float32
    )
    stat_tr = (
        np.ascontiguousarray(
            prepared.normalizer.normalize_static(prepared.train.static_inputs), dtype=np.float32
        )
        if prepared.train.static_inputs is not None and prepared.train.static_inputs.shape[1] > 0
        else None
    )
    y_tr = np.ascontiguousarray(
        prepared.normalizer.normalize_targets(prepared.train.targets), dtype=np.float32
    )
    prep_s = time.perf_counter() - t_prep0

    torch.manual_seed(config.seed)
    model = build_model(config)
    model.fit_summary_whitening(
        torch.from_numpy(win_tr),
        None if stat_tr is None else torch.from_numpy(stat_tr),
    )

    train_breakdown: dict[str, Any] = {}
    if resolved == "native":
        from bayesian_neural.core.native_backend import NativePfpTrainer

        trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=config.batch_size * 2)
        try:
            t_pre0 = time.perf_counter()
            fb, sx, vx = trainer.engine.precompute_inputs(win_tr, stat_tr)
            precompute_s = time.perf_counter() - t_pre0

            n_rows = len(y_tr)
            t_perm0 = time.perf_counter()
            gen = torch.Generator().manual_seed(int(config.seed) + _SHUFFLE_EPOCH_STRIDE)
            perm = torch.randperm(n_rows, generator=gen).numpy().astype(np.int32)
            perm_s = time.perf_counter() - t_perm0

            t_ep0 = time.perf_counter()
            trainer.train_epoch(
                fb,
                sx,
                vx,
                y_tr,
                batch_size=config.batch_size,
                permutation=perm,
                loss_mode=config.loss_mode,
                student_t_df=config.student_t_df,
                kl_scale=0.1 / float(max(1, n_rows)),
                lr=config.learning_rate,
                skip_mu_lr_scale=3.0,
                rho_lr_scale=2.0,
                grad_clip=config.gradient_clip,
            )
            epoch_s = time.perf_counter() - t_ep0

            t_eb0 = time.perf_counter()
            trainer.eb_update(0.1)
            trainer.sync_to_engine()
            eb_sync_s = time.perf_counter() - t_eb0

            train_breakdown = {
                "train_rows": n_rows,
                "prep_s": round(prep_s, 4),
                "precompute_s": round(precompute_s, 4),
                "perm_gen_s": round(perm_s, 4),
                "train_epoch_s": round(epoch_s, 4),
                "eb_plus_sync_s": round(eb_sync_s, 4),
            }
        finally:
            trainer.close()
    elif resolved == "mlx":
        from bayesian_neural.core.mlx_backend import MlxBNN, MlxModelConfig, train_mlx

        mlx_cfg = MlxModelConfig.from_run_config(config)
        mlx_model = MlxBNN(mlx_cfg, seed=config.seed)
        mlx_model.load_state_dict(model.state_dict())
        t_pre0 = time.perf_counter()
        mlx_model.precompute_inputs(win_tr, stat_tr, device="auto")
        precompute_s = time.perf_counter() - t_pre0

        res_mlx = train_mlx(
            train_win=win_tr,
            train_static=stat_tr,
            train_target=y_tr,
            val_win=win_tr[:512],
            val_static=None if stat_tr is None else stat_tr[:512],
            val_target=y_tr[:512],
            test_win=win_tr[:64],
            test_static=None if stat_tr is None else stat_tr[:64],
            test_target=y_tr[:64],
            config=mlx_cfg,
            horizon=config.horizon,
            batch_size=config.batch_size,
            epochs=1,
            min_epochs=1,
            patience=1,
            learning_rate=config.learning_rate,
            seed=config.seed,
            device="auto",
        )
        train_breakdown = {
            "train_rows": len(y_tr),
            "prep_s": round(prep_s, 4),
            "precompute_s": round(precompute_s, 4),
            "train_epoch_s": round(float(res_mlx.train_seconds), 4),
            "eval_s": round(float(res_mlx.eval_seconds), 4),
        }
    else:
        win_t = torch.from_numpy(win_tr)
        stat_t = None if stat_tr is None else torch.from_numpy(stat_tr)
        y_t = torch.from_numpy(y_tr)
        t_pre0 = time.perf_counter()
        pre = model.precompute_inputs(win_t, stat_t)
        precompute_s = time.perf_counter() - t_pre0
        opt = _optimizer(model, config)
        t_ep0 = time.perf_counter()
        train_epoch(
            model,
            win_t,
            y_t,
            opt,
            config,
            1,
            torch.device("cpu"),
            static_inputs=stat_t,
            shuffle=True,
            precomputed=pre,
        )
        epoch_s = time.perf_counter() - t_ep0
        train_breakdown = {
            "train_rows": len(y_tr),
            "prep_s": round(prep_s, 4),
            "precompute_s": round(precompute_s, 4),
            "train_epoch_s": round(epoch_s, 4),
        }

    infer_breakdown: dict[str, Any] = {}
    rng = np.random.default_rng(7)
    if resolved == "native":
        from bayesian_neural.core.native_backend import NativePfpEngine

        engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=max(batches))
        try:
            for b in batches:
                w = np.ascontiguousarray(
                    rng.normal(
                        0.0, 1.0, size=(b, config.window_size, config.resolved_dynamic_features)
                    ),
                    dtype=np.float32,
                )
                s = (
                    np.ascontiguousarray(
                        rng.normal(0.0, 1.0, size=(b, config.resolved_static_features)),
                        dtype=np.float32,
                    )
                    if config.resolved_static_features > 0
                    else None
                )
                om = np.empty(b, dtype=np.float32)
                oa = np.empty(b, dtype=np.float32)
                oe = np.empty(b, dtype=np.float32)
                ot = np.empty(b, dtype=np.float32)
                iters = 300 if b <= 16 else (80 if b <= 256 else 20)
                warmup = 20 if b <= 16 else 5
                pre_ms = _time_fn_ms(
                    lambda w=w, s=s: engine.precompute_inputs(w, s),
                    warmup=warmup,
                    iters=iters,
                )
                fb, sx, vx = engine.precompute_inputs(w, s)
                fwd_ms = _time_fn_ms(
                    lambda fb=fb, sx=sx, vx=vx, om=om, oa=oa, oe=oe, ot=ot: (
                        engine.predict_precomputed_into(
                            fb,
                            sx,
                            vx,
                            out_mean=om,
                            out_aleatoric=oa,
                            out_epistemic=oe,
                            out_total=ot,
                        )
                    ),
                    warmup=warmup,
                    iters=iters,
                )
                e2e_ms = _time_fn_ms(
                    lambda w=w, s=s, om=om, oa=oa, oe=oe, ot=ot: engine.predict_into(
                        w, s, out_mean=om, out_aleatoric=oa, out_epistemic=oe, out_total=ot
                    ),
                    warmup=warmup,
                    iters=iters,
                )
                infer_breakdown[str(b)] = {
                    "precompute_p50_ms": pre_ms["p50_ms"],
                    "forward_precomputed_p50_ms": fwd_ms["p50_ms"],
                    "end_to_end_p50_ms": e2e_ms["p50_ms"],
                    "rows_per_s": round(b / max(e2e_ms["p50_ms"] / 1000.0, math.ulp(0.0)), 1),
                }
        finally:
            engine.close()
    elif resolved == "mlx":
        import mlx.core as mx

        from bayesian_neural.core.mlx_backend import MlxBNN, MlxModelConfig

        mlx_cfg = MlxModelConfig.from_run_config(config)
        mlx_model = MlxBNN(mlx_cfg, seed=config.seed)
        mlx_model.load_state_dict(model.state_dict())
        for b in batches:
            w = np.ascontiguousarray(
                rng.normal(
                    0.0, 1.0, size=(b, config.window_size, config.resolved_dynamic_features)
                ),
                dtype=np.float32,
            )
            s = (
                np.ascontiguousarray(
                    rng.normal(0.0, 1.0, size=(b, config.resolved_static_features)),
                    dtype=np.float32,
                )
                if config.resolved_static_features > 0
                else None
            )
            iters = 300 if b <= 16 else (80 if b <= 256 else 20)
            warmup = 20 if b <= 16 else 5
            pre_ms = _time_fn_ms(
                lambda w=w, s=s: mlx_model.precompute_inputs(w, s, device="auto"),
                warmup=warmup,
                iters=iters,
            )
            pre_mx = mlx_model.precompute_inputs(w, s, device="auto")

            def _fwd_mx(pre_mx=pre_mx) -> None:
                out_mx = mlx_model.predict_precomputed(pre_mx, device="auto", compiled=True)
                mx.eval(out_mx.mean, out_mx.total_variance)

            def _e2e_mx(w=w, s=s) -> None:
                out_mx = mlx_model.predict(w, s, device="auto", compiled=True)
                mx.eval(out_mx.mean, out_mx.total_variance)

            fwd_ms = _time_fn_ms(_fwd_mx, warmup=warmup, iters=iters)
            e2e_ms = _time_fn_ms(_e2e_mx, warmup=warmup, iters=iters)
            infer_breakdown[str(b)] = {
                "precompute_p50_ms": pre_ms["p50_ms"],
                "forward_precomputed_p50_ms": fwd_ms["p50_ms"],
                "end_to_end_p50_ms": e2e_ms["p50_ms"],
                "rows_per_s": round(b / max(e2e_ms["p50_ms"] / 1000.0, math.ulp(0.0)), 1),
            }
    else:
        model.eval()
        for b in batches:
            w_t = torch.randn(b, config.window_size, config.resolved_dynamic_features)
            s_t = (
                torch.randn(b, config.resolved_static_features)
                if config.resolved_static_features > 0
                else None
            )
            iters = 200 if b <= 16 else (50 if b <= 256 else 15)
            warmup = 10 if b <= 16 else 3
            with torch.inference_mode():
                pre_ms = _time_fn_ms(
                    lambda w_t=w_t, s_t=s_t: model.precompute_inputs(w_t, s_t),
                    warmup=warmup,
                    iters=iters,
                )
                pre = model.precompute_inputs(w_t, s_t)
                fwd_ms = _time_fn_ms(
                    lambda pre=pre: model.forward_precomputed(pre),
                    warmup=warmup,
                    iters=iters,
                )
                e2e_ms = _time_fn_ms(
                    lambda w_t=w_t, s_t=s_t: model(w_t, s_t),
                    warmup=warmup,
                    iters=iters,
                )
            infer_breakdown[str(b)] = {
                "precompute_p50_ms": pre_ms["p50_ms"],
                "forward_precomputed_p50_ms": fwd_ms["p50_ms"],
                "end_to_end_p50_ms": e2e_ms["p50_ms"],
                "rows_per_s": round(b / max(e2e_ms["p50_ms"] / 1000.0, math.ulp(0.0)), 1),
            }

    return {
        "mode": "breakdown",
        "profile": profile,
        "backend": resolved,
        "input_width": config.window_size * config.resolved_dynamic_features
        + config.resolved_static_features,
        "static_features": config.resolved_static_features,
        "train_breakdown": train_breakdown,
        "inference_breakdown": infer_breakdown,
    }


def _compare_reports(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for key in ("epoch_s", "total_s", "pfp_seconds"):
        if key in current and key in baseline and current[key] > 0:
            diff[f"{key}_speedup"] = round(float(baseline[key]) / float(current[key]), 3)
    if "batches" in current and "batches" in baseline:
        b_cmp: dict[str, Any] = {}
        for b_str, cur_b in current["batches"].items():
            base_b = baseline["batches"].get(b_str)
            if base_b and cur_b.get("pfp_seconds", 0) > 0:
                b_cmp[b_str] = {
                    "baseline_s": base_b.get("pfp_seconds"),
                    "current_s": cur_b.get("pfp_seconds"),
                    "speedup": round(float(base_b["pfp_seconds"]) / float(cur_b["pfp_seconds"]), 3),
                }
        if b_cmp:
            diff["batches"] = b_cmp
    if "inference_breakdown" in current and "inference_breakdown" in baseline:
        ib_cmp: dict[str, Any] = {}
        for b_str, cur_b in current["inference_breakdown"].items():
            base_b = baseline["inference_breakdown"].get(b_str)
            if base_b and cur_b.get("end_to_end_p50_ms", 0) > 0:
                ib_cmp[b_str] = {
                    "baseline_ms": base_b.get("end_to_end_p50_ms"),
                    "current_ms": cur_b.get("end_to_end_p50_ms"),
                    "speedup": round(
                        float(base_b["end_to_end_p50_ms"]) / float(cur_b["end_to_end_p50_ms"]), 3
                    ),
                }
        if ib_cmp:
            diff["inference_breakdown"] = ib_cmp
    for sub in ("epoch", "full", "inference", "breakdown"):
        if (
            sub in current
            and sub in baseline
            and isinstance(current[sub], dict)
            and isinstance(baseline[sub], dict)
        ):
            sub_cmp = _compare_reports(current[sub], baseline[sub])
            if sub_cmp:
                diff[sub] = sub_cmp
    return diff


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--profile",
        choices=("default", "canonical27"),
        default=None,
        help="Workload profile (default or canonical27).",
    )
    common.add_argument(
        "--backend",
        choices=("auto", "torch", "mlx", "native"),
        default=None,
        help="Execution backend.",
    )
    common.add_argument(
        "--batch-sizes",
        default=None,
        help="Comma-separated batch sizes for inference/breakdown (e.g. 1,16,256,4096).",
    )
    common.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save JSON benchmark report to path.",
    )
    common.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare timings against a previously saved JSON report.",
    )

    parser = argparse.ArgumentParser(
        description="Benchmark analytical BNN training and inference.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="mode")
    for name, help_text in (
        ("epoch", "One analytical BNN training epoch"),
        ("full", "Short end-to-end training + validation selection"),
        ("inference", "Analytical PFP vs MC(20) and MC(50) inference sweep"),
        ("breakdown", "Stage-by-stage training and inference timing breakdown"),
        ("all", "Run epoch, full, inference, and breakdown benchmarks"),
    ):
        subparsers.add_parser(name, help=help_text, parents=[common])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    mode = args.mode or "epoch"
    profile = args.profile or ("canonical27" if mode == "breakdown" else "default")
    backend = args.backend or "auto"
    batch_sizes = _parse_batch_sizes(args.batch_sizes)

    if mode == "epoch":
        report: dict[str, Any] = run_epoch(profile=profile, backend=backend)
    elif mode == "full":
        report = run_full(profile=profile, backend=backend)
    elif mode == "inference":
        report = run_inference(profile=profile, backend=backend, batch_sizes=batch_sizes)
    elif mode == "breakdown":
        report = run_breakdown(profile=profile, backend=backend, batch_sizes=batch_sizes)
    elif mode == "all":
        report = {
            "mode": "all",
            "profile": profile,
            "backend": _resolve_exec_backend(backend),
            "epoch": run_epoch(profile=profile, backend=backend),
            "full": run_full(profile=profile, backend=backend),
            "inference": run_inference(profile=profile, backend=backend, batch_sizes=batch_sizes),
            "breakdown": run_breakdown(profile=profile, backend=backend, batch_sizes=batch_sizes),
        }
    else:
        parser.print_help(sys.stderr)
        return 1

    if args.compare is not None:
        baseline = json.loads(args.compare.read_text())
        report["comparison"] = _compare_reports(report, baseline)

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
