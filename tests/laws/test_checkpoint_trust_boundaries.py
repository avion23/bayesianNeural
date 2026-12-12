"""Eternal law: Schema-8 checkpoint round-trip parity and fail-closed trust boundaries."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bayesian_neural.core import RunConfig
from bayesian_neural.engine import (
    MODEL_TYPE,
    SCHEMA_VERSION,
    BayesianPredictor,
    load_checkpoint_payload,
    save_checkpoint,
    train_model,
)
from bayesian_neural.market import MarketSeries, prepare_data

_SIDE_EFFECT_TRIGGERED = False


def _trigger_side_effect() -> None:
    global _SIDE_EFFECT_TRIGGERED
    _SIDE_EFFECT_TRIGGERED = True


class _UntrustedPickleBomb:
    """Malicious reduce payload that must never be executed by weights_only=True."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_trigger_side_effect, ())


def _synthetic_market(bars: int = 420, seed: int = 33) -> MarketSeries:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=bars)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.full(bars, 150.0)
    ts = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def test_schema8_save_load_roundtrip_and_prediction_parity(tmp_path: Path) -> None:
    """Schema-8 checkpoint round-trip preserves exact model outputs and predictor API."""
    market = _synthetic_market(420, seed=14)
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        gk_horizons=(4,),
        hidden_sizes=(12, 6),
        epochs=4,
        min_epochs=2,
        patience=4,
    )
    data = prepare_data(market, cfg)
    result = train_model(cfg, data, close=market.close)

    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(ckpt_path, result)
    payload = load_checkpoint_payload(ckpt_path)
    assert payload["schema_version"] == SCHEMA_VERSION == 8
    assert payload["model_type"] == MODEL_TYPE

    predictor_torch = BayesianPredictor.load(ckpt_path, device="cpu", backend="torch")
    assert predictor_torch.config == cfg
    assert predictor_torch.expected_interval_ns == data.expected_interval_ns

    # Normalized test-row prediction parity (bitwise on torch, <= 1e-5 on auto/native).
    norm_win = data.normalizer.normalize_inputs(data.test.inputs[0])
    assert data.test.static_inputs is not None
    norm_static = data.normalizer.normalize_static(data.test.static_inputs[0])
    out_torch = predictor_torch.predict_normalized(norm_win, norm_static)
    out_orig = result.model.predict(
        torch.from_numpy(norm_win).unsqueeze(0),
        torch.from_numpy(norm_static).unsqueeze(0),
    )
    assert torch.equal(out_torch.mean, out_orig.mean)
    assert torch.equal(out_torch.aleatoric_variance, out_orig.aleatoric_variance)
    assert torch.equal(out_torch.epistemic_variance, out_orig.epistemic_variance)
    assert torch.equal(out_torch.total_variance, out_orig.total_variance)

    predictor_auto = BayesianPredictor.load(ckpt_path, device="cpu", backend="auto")
    try:
        out_auto = predictor_auto.predict_normalized(norm_win, norm_static)
        assert torch.allclose(out_auto.mean, out_orig.mean, atol=1e-5, rtol=1e-5)
        assert torch.allclose(
            out_auto.aleatoric_variance, out_orig.aleatoric_variance, atol=1e-5, rtol=1e-5
        )
        assert torch.allclose(
            out_auto.epistemic_variance, out_orig.epistemic_variance, atol=1e-5, rtol=1e-5
        )
        assert torch.allclose(
            out_auto.total_variance, out_orig.total_variance, atol=1e-5, rtol=1e-5
        )

        market_pred = predictor_auto.predict_market(market)
        assert math.isfinite(float(market_pred["mean"] or 0.0))
        assert float(market_pred["total_variance"] or 0.0) > 0.0
    finally:
        predictor_auto.close()
        predictor_torch.close()


def test_checkpoint_rejects_corrupt_schema_model_type_and_non_finite_tensors(
    tmp_path: Path,
) -> None:
    """Trust boundaries fail closed on corrupt bytes, bad metadata, and NaN/Inf/sparse tensors."""
    market = _synthetic_market(360, seed=22)
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        rv_horizons=(4,),
        hidden_sizes=(8,),
        epochs=3,
        min_epochs=2,
        patience=3,
    )
    data = prepare_data(market, cfg)
    result = train_model(cfg, data, close=market.close)
    valid_ckpt = tmp_path / "valid.pt"
    save_checkpoint(valid_ckpt, result)
    base_payload = load_checkpoint_payload(valid_ckpt)

    # 1) Corrupt / truncated / empty files.
    for name, raw in (
        ("empty.pt", b""),
        ("garbage.pt", b"not-a-valid-pytorch-archive-0123456789"),
        ("truncated.pt", valid_ckpt.read_bytes()[:64]),
    ):
        bad_file = tmp_path / name
        bad_file.write_bytes(raw)
        with pytest.raises((EOFError, RuntimeError, ValueError, pickle.UnpicklingError)):
            BayesianPredictor.load(bad_file)

    # 2) Wrong schema_version (v7, v9, bool, str).
    for bad_ver in (7, 9, "8", True):
        bad_payload = dict(base_payload)
        bad_payload["schema_version"] = bad_ver
        bad_path = tmp_path / f"bad_ver_{bad_ver!r}.pt"
        torch.save(bad_payload, bad_path)
        with pytest.raises(ValueError, match="schema"):
            BayesianPredictor.load(bad_path)

    # 3) Mismatched model_type.
    for bad_type in ("wrong_model", 42):
        bad_payload = dict(base_payload)
        bad_payload["model_type"] = bad_type
        bad_path = tmp_path / f"bad_type_{bad_type!r}.pt"
        torch.save(bad_payload, bad_path)
        with pytest.raises(ValueError, match="model_type"):
            BayesianPredictor.load(bad_path)

    # 4) Missing / extra top-level keys & contract mismatch.
    missing_key = dict(base_payload)
    del missing_key["history"]
    torch.save(missing_key, tmp_path / "missing_key.pt")
    with pytest.raises(ValueError, match="keys"):
        load_checkpoint_payload(tmp_path / "missing_key.pt")

    bad_names = dict(base_payload)
    bad_names["static_feature_names"] = ["tampered_feature"]
    torch.save(bad_names, tmp_path / "bad_names.pt")
    with pytest.raises(ValueError, match="contract"):
        load_checkpoint_payload(tmp_path / "bad_names.pt")

    # 5) Non-finite tensor values (NaN, +Inf, -Inf) in state_dict.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_state = {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in base_payload["model_state_dict"].items()
        }
        bad_state["bnn_layers.0.weight_mu"][0, 0] = bad_val
        bad_payload = dict(base_payload, model_state_dict=bad_state)
        bad_path = tmp_path / f"nonfinite_{bad_val}.pt"
        torch.save(bad_payload, bad_path)
        with pytest.raises(ValueError, match="non-finite"):
            BayesianPredictor.load(bad_path)

    # 6) Non-strided tensor (sparse COO) rejected cleanly.
    sparse_state = dict(base_payload["model_state_dict"])
    sparse_state["bnn_layers.0.weight_mu"] = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1.0]), (8, 37)
    )
    sparse_payload = dict(base_payload, model_state_dict=sparse_state)
    torch.save(sparse_payload, tmp_path / "sparse.pt")
    with pytest.raises((ValueError, RuntimeError)):
        load_checkpoint_payload(tmp_path / "sparse.pt")


def test_checkpoint_rejects_untrusted_pickle_without_execution(tmp_path: Path) -> None:
    """weights_only=True rejects arbitrary pickled callables without invoking __reduce__."""
    global _SIDE_EFFECT_TRIGGERED
    _SIDE_EFFECT_TRIGGERED = False

    # Construct a raw pickle payload containing an untrusted object inside a valid-looking zip/pickle.
    evil_path = tmp_path / "untrusted.pt"
    with evil_path.open("wb") as stream:
        pickle.dump({"exploit": _UntrustedPickleBomb()}, stream)

    # Verify _UntrustedPickleBomb didn't fire on dump, and fails closed on load.
    assert _SIDE_EFFECT_TRIGGERED is False
    with pytest.raises((RuntimeError, ValueError, pickle.UnpicklingError)):
        load_checkpoint_payload(evil_path)
    assert _SIDE_EFFECT_TRIGGERED is False

    # Also test torch.save wrapping an untrusted object directly.
    evil_torch_path = tmp_path / "untrusted_torch.pt"
    torch.save({"schema_version": 8, "payload": _UntrustedPickleBomb()}, evil_torch_path)
    assert _SIDE_EFFECT_TRIGGERED is False
    with pytest.raises((RuntimeError, ValueError, pickle.UnpicklingError)):
        BayesianPredictor.load(evil_torch_path)
    assert _SIDE_EFFECT_TRIGGERED is False
