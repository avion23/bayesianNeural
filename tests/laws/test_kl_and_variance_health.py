"""Eternal laws: bounded KL, non-collapsing variance, and zero dead neurons."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from bayesian_neural.core import RunConfig, audit_model_weights
from bayesian_neural.engine import train_model
from bayesian_neural.market import MarketSeries, prepare_data


def _synthetic_market(count: int = 560, seed: int = 19) -> MarketSeries:
    rng = np.random.default_rng(seed)
    # Regime-switching stochastic volatility so WSP-2 + MuonNGVI sees genuine heteroscedasticity.
    vol = np.where(np.sin(np.linspace(0.0, 6.0 * math.pi, count)) > 0.0, 0.006, 0.002)
    rets = rng.normal(0.0, vol)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = np.abs(rets) + 0.001
    return MarketSeries(
        np.arange(count, dtype=np.int64) * 60_000_000_000,
        open_,
        np.maximum(open_, close) * (1.0 + spread),
        np.minimum(open_, close) * (1.0 - spread),
        close,
        np.full(count, 100.0),
    )


def _with_wsp2(base: RunConfig, *, use_swim: bool = True) -> RunConfig:
    if hasattr(base, "init_method"):
        return replace(base, init_method="wsp2", wsp2_use_swim=use_swim)  # type: ignore[call-arg]

    @dataclass(frozen=True)
    class _Wsp2RunConfig(RunConfig):
        init_method: str = "wsp2"
        wsp2_use_swim: bool = use_swim

    return _Wsp2RunConfig(**base.to_dict())


def _total_bayesian_weights(model: torch.nn.Module) -> int:
    return sum(
        layer.weight_mu.numel() + layer.bias_mu.numel()
        for layer in model._all_bayesian_layers()  # type: ignore[operator]
    )


@pytest.mark.parametrize("loss_mode", ["hybrid_predictive_crps", "elbo_gaussian"])
@pytest.mark.parametrize("seed", [0, 7])
def test_wsp2_muon_ngvi_preserves_zero_dead_neurons_healthy_kl_and_ood_epistemic(
    loss_mode: str,
    seed: int,
) -> None:
    """WSP-2 -> MuonNGVI keeps dead_hidden==0, bounded KL/weight, epi>0, and OOD_10x > ID."""
    market = _synthetic_market(560, seed=19 + seed)
    base_cfg = RunConfig(
        window_size=8,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12, 24),
        gk_horizons=(4, 12),
        semivariance_horizons=(12,),
        hidden_sizes=(24, 12),
        epochs=6,
        min_epochs=3,
        patience=6,
        batch_size=32,
        learning_rate=1e-3,
        kl_weight=0.5,
        kl_warmup_epochs=2,
        optimizer="muon_ngvi",
        loss_mode=loss_mode,  # type: ignore[arg-type]
        eb_enabled=True,
        eb_burnin_epochs=3,
        eb_prior_floor=0.05,
        free_bits_per_neuron=20.0,
        seed=seed,
        device="cpu",
    )
    cfg = _with_wsp2(base_cfg, use_swim=True)
    data = prepare_data(market, cfg)
    res = train_model(cfg, data, close=market.close, backend="torch")

    audit = audit_model_weights(res.model)
    assert audit.hidden_dead_neuron_count == 0

    total_weights = _total_bayesian_weights(res.model)
    kl_per_weight = audit.total_kl_divergence / float(total_weights)
    assert 0.01 <= kl_per_weight <= 2.0, (
        f"KL/weight out of healthy regime [0.01, 2.0]: {kl_per_weight:.4f}"
    )

    mean_epi = float(res.test.predictions.epistemic_variance.mean())
    assert math.isfinite(mean_epi) and mean_epi > 0.0

    # OOD 10x shock must strictly exceed ID epistemic variance.
    test_win = torch.from_numpy(data.normalizer.normalize_inputs(data.test.inputs))
    assert data.test.static_inputs is not None
    test_static = torch.from_numpy(data.normalizer.normalize_static(data.test.static_inputs))
    out_id = res.model.predict(test_win, test_static)
    out_ood = res.model.predict(test_win * 10.0, test_static * 10.0)
    epi_id = float(out_id.epistemic_variance.mean().item())
    epi_ood = float(out_ood.epistemic_variance.mean().item())
    assert epi_ood > epi_id, f"OOD 10x epistemic ({epi_ood}) did not exceed ID ({epi_id})"

    # Every Bayesian layer's posterior std must remain strictly above std_floor (no decay collapse).
    for layer in res.model._all_bayesian_layers():
        w_std, b_std = layer.posterior_std()
        assert float(w_std.min().item()) > layer.std_floor
        assert float(b_std.min().item()) > layer.std_floor
