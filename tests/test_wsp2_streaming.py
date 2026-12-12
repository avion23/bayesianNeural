"""Unit tests for streaming WSP-2 compilation in bayesian_neural.core.weight_space."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from bayesian_neural.core import RunConfig, compile_analytical_weights
from bayesian_neural.core.weight_space import _RawNormalizedWindowSource
from bayesian_neural.market import Normalizer


def _synthetic_raw_wsp2_inputs(
    *,
    n_rows: int = 17000,
    window_size: int = 10,
    num_features: int = 6,
    num_static: int = 4,
    seed: int = 131,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Normalizer]:
    rng = np.random.default_rng(seed)
    raw_win = rng.normal(0.5, 1.8, size=(n_rows, window_size, num_features)).astype(np.float32)
    raw_static = rng.normal(-0.3, 1.4, size=(n_rows, num_static)).astype(np.float32)
    ret_col = 3 if num_features > 3 else 0
    y = (
        0.40 * raw_win[:, -1, ret_col]
        + 0.25 * np.tanh(raw_win[:, 0, 1 % num_features] - raw_win[:, -1, 2 % num_features])
        + (0.30 * np.tanh(raw_static[:, 0]) if num_static > 0 else 0.0)
        + rng.normal(0.0, 0.25, size=n_rows)
    ).astype(np.float32)
    normalizer = Normalizer(
        feature_center=np.full(num_features, 0.5, dtype=np.float32),
        feature_scale=np.full(num_features, 1.8, dtype=np.float32),
        target_scale=1.0,
        target_center=0.0,
        static_center=np.full(num_static, -0.3, dtype=np.float32),
        static_scale=np.full(num_static, 1.4, dtype=np.float32),
    )
    return raw_win, raw_static, y, normalizer


@pytest.mark.parametrize("use_swim", [True, False])
@pytest.mark.parametrize("has_static", [True, False])
@pytest.mark.parametrize("use_summary_skip", [True, False])
def test_compile_analytical_weights_streaming_matches_eager_and_caps_chunks(
    use_swim: bool,
    has_static: bool,
    use_summary_skip: bool,
) -> None:
    """Streaming WSP-2 with >16384 rows normalizes <=16384-row chunks and matches eager <=1e-5."""
    raw_win, raw_static, y, normalizer = _synthetic_raw_wsp2_inputs(
        n_rows=17000,
        window_size=10,
        num_features=6,
        num_static=4,
        seed=17 + int(use_swim) + 2 * int(has_static) + 4 * int(use_summary_skip),
    )
    cfg = RunConfig(
        window_size=10,
        horizon=4,
        input_features=6,
        rv_horizons=(4, 12) if has_static else (),
        gk_horizons=(4,) if has_static else (),
        semivariance_horizons=(12,) if has_static else (),
        hidden_sizes=(24, 12),
        use_summary_skip=use_summary_skip,
    )

    norm_win = normalizer.normalize_inputs(raw_win)
    norm_static = normalizer.normalize_static(raw_static) if has_static else None

    eager_model = compile_analytical_weights(
        norm_win,
        y,
        norm_static,
        config=cfg,
        method="wsp2",
        use_swim=use_swim,
    )

    in_chunk_sizes: list[int] = []
    static_chunk_sizes: list[int] = []

    def _spy_norm_inputs(arr: np.ndarray) -> np.ndarray:
        in_chunk_sizes.append(int(arr.shape[0]))
        return normalizer.normalize_inputs(arr)

    def _spy_norm_static(arr: np.ndarray) -> np.ndarray:
        static_chunk_sizes.append(int(arr.shape[0]))
        return normalizer.normalize_static(arr)

    stream_model = compile_analytical_weights(
        raw_win,
        y,
        raw_static if has_static else None,
        config=cfg,
        method="wsp2",
        use_swim=use_swim,
        normalize_inputs=_spy_norm_inputs,
        normalize_static=_spy_norm_static if has_static else None,
    )

    assert in_chunk_sizes and max(in_chunk_sizes) <= 16384
    if has_static:
        assert static_chunk_sizes and max(static_chunk_sizes) <= 16384
    else:
        assert not static_chunk_sizes

    for (na, pa), (nb, pb) in zip(
        eager_model.named_parameters(), stream_model.named_parameters(), strict=True
    ):
        assert na == nb
        torch.testing.assert_close(pa, pb, atol=1e-5, rtol=1e-5)

    for (na, ba), (nb, bb) in zip(
        eager_model.named_buffers(), stream_model.named_buffers(), strict=True
    ):
        assert na == nb
        torch.testing.assert_close(ba, bb, atol=1e-5, rtol=1e-5)

    probe_win = torch.from_numpy(norm_win[:128])
    probe_static = None if norm_static is None else torch.from_numpy(norm_static[:128])
    with torch.inference_mode():
        out_eager = eager_model(probe_win, probe_static)
        out_stream = stream_model(probe_win, probe_static)

    torch.testing.assert_close(out_eager.mean, out_stream.mean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out_eager.aleatoric_variance, out_stream.aleatoric_variance, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out_eager.epistemic_variance, out_stream.epistemic_variance, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out_eager.total_variance, out_stream.total_variance, atol=1e-5, rtol=1e-5
    )


def test_compile_analytical_weights_streaming_partial_rv_static_and_tensor_inputs() -> None:
    """Streaming mode supports partial num_rv_static_features and raw torch.Tensor inputs."""
    raw_win, raw_static, y, normalizer = _synthetic_raw_wsp2_inputs(
        n_rows=500,
        window_size=8,
        num_features=6,
        num_static=4,
        seed=211,
    )
    base_cfg = RunConfig(
        window_size=8,
        horizon=4,
        input_features=6,
        rv_horizons=(4, 12),
        gk_horizons=(4,),
        semivariance_horizons=(12,),
        hidden_sizes=(16, 8),
    )
    cfg = replace(base_cfg.model_config, num_rv_static_features=2)

    norm_win = normalizer.normalize_inputs(raw_win)
    norm_static = normalizer.normalize_static(raw_static)
    eager_model = compile_analytical_weights(
        norm_win,
        y,
        norm_static,
        config=cfg,
        method="wsp2",
        use_swim=True,
    )
    stream_model = compile_analytical_weights(
        torch.from_numpy(raw_win),
        torch.from_numpy(y),
        torch.from_numpy(raw_static),
        config=cfg,
        method="wsp2",
        use_swim=True,
        normalize_inputs=normalizer.normalize_inputs,
        normalize_static=normalizer.normalize_static,
    )

    for pa, pb in zip(eager_model.parameters(), stream_model.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, atol=1e-5, rtol=1e-5)

    with torch.inference_mode():
        out_eager = eager_model(torch.from_numpy(norm_win[:64]), torch.from_numpy(norm_static[:64]))
        out_stream = stream_model(
            torch.from_numpy(norm_win[:64]), torch.from_numpy(norm_static[:64])
        )
    torch.testing.assert_close(out_eager.mean, out_stream.mean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out_eager.total_variance, out_stream.total_variance, atol=1e-5, rtol=1e-5
    )


def test_raw_normalized_window_source_chunk_and_row_limits_and_errors() -> None:
    """_RawNormalizedWindowSource enforces chunk limits, get_rows chunking, and finiteness."""
    raw_win, raw_static, y, normalizer = _synthetic_raw_wsp2_inputs(
        n_rows=40,
        window_size=4,
        num_features=3,
        num_static=2,
        seed=307,
    )
    seen_calls: list[int] = []

    def _spy_in(arr: np.ndarray) -> np.ndarray:
        seen_calls.append(int(arr.shape[0]))
        return normalizer.normalize_inputs(arr)

    source = _RawNormalizedWindowSource(
        raw_win,
        raw_static,
        normalize_inputs=_spy_in,
        normalize_static=normalizer.normalize_static,
        chunk_size=12,
    )

    w_c, s_c = source.get_chunk(5, 17)
    assert w_c.shape == (12, 4, 3) and w_c.dtype == torch.float32
    assert s_c is not None and s_c.shape == (12, 2) and s_c.dtype == torch.float32

    idx = np.arange(0, 30, dtype=np.int64)
    w_r, s_r = source.get_rows(idx)
    assert w_r.shape == (30, 4, 3)
    assert s_r is not None and s_r.shape == (30, 2)
    assert max(seen_calls) <= 12
    torch.testing.assert_close(w_r, torch.from_numpy(normalizer.normalize_inputs(raw_win[:30])))

    with pytest.raises(ValueError, match="exceeds limit"):
        source.get_chunk(0, 13)

    with pytest.raises(ValueError, match="method"):
        compile_analytical_weights(
            raw_win,
            y,
            raw_static,
            hidden_sizes=(8, 4),
            method="invalid",  # type: ignore[arg-type]
            normalize_inputs=normalizer.normalize_inputs,
        )

    with pytest.raises(ValueError, match="normalize_static requires normalize_inputs"):
        compile_analytical_weights(
            raw_win,
            y,
            raw_static,
            hidden_sizes=(8, 4),
            normalize_static=normalizer.normalize_static,
        )

    bad_win = raw_win.copy()
    bad_win[3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compile_analytical_weights(
            bad_win,
            y,
            raw_static,
            hidden_sizes=(8, 4),
            normalize_inputs=normalizer.normalize_inputs,
            normalize_static=normalizer.normalize_static,
        )
