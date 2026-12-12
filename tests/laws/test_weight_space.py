"""Eternal laws for Weight-Space Programming (WSP-Audit, WSP-0, WSP-1, WSP-Patch)."""

from __future__ import annotations

import ast
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from bayesian_neural.core import (
    FEATURE_NAMES,
    RunConfig,
    gaussian_nll,
)
from bayesian_neural.core.weight_space import (
    WeightAuditReport,
    WeightPatchReport,
    audit_model_weights,
    compile_analytical_weights,
    compile_domain_prior_weights,
    patch_model_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WSP_SOURCE = REPO_ROOT / "bayesian_neural/core/weight_space.py"


def _make_nonlinear_heteroscedastic_dataset(
    *,
    n_train: int = 320,
    n_val: int = 120,
    n_test: int = 160,
    window_size: int = 16,
    num_features: int = 6,
    num_static: int = 4,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Generate deterministic nonlinear + heteroscedastic synthetic financial volatility data."""
    rng = np.random.default_rng(seed)
    total = n_train + n_val + n_test

    # Latent regime volatility & jump state.
    regime_vol = np.exp(rng.normal(-0.2, 0.55, size=total))
    vol_shock = rng.uniform(0.0, 1.0, size=total)
    # Build OHLCV-like dynamic window [total, W, D].
    win = np.zeros((total, window_size, num_features), dtype=np.float32)
    for i in range(total):
        scale = regime_vol[i] * (0.6 + 0.8 * (vol_shock[i] > 0.7))
        ret = rng.normal(0.0, scale, size=window_size)
        # Recent burst in last 3 bars
        if vol_shock[i] > 0.5:
            ret[-3:] *= 1.6
        if num_features >= 6:
            win[i, :, 0] = ret * 0.3
            win[i, :, 1] = np.abs(ret) + rng.uniform(0.05, 0.4, size=window_size) * scale
            win[i, :, 2] = -np.abs(ret) - rng.uniform(0.05, 0.4, size=window_size) * scale
            win[i, :, 3] = ret
            win[i, :, 4] = rng.normal(0.0, 0.5, size=window_size)
            win[i, :, 5] = np.roll(ret, 1)
        else:
            for d in range(num_features):
                win[i, :, d] = ret + 0.1 * rng.normal(0.0, scale, size=window_size)

    if num_static > 0:
        static = np.zeros((total, num_static), dtype=np.float32)
        base_log_rv = np.log(regime_vol**2 + 1e-4)
        for j in range(num_static):
            decay = 1.0 - 0.15 * j
            static[:, j] = (
                decay * base_log_rv
                + 0.35 * (vol_shock if j == 0 else 0.0)
                + rng.normal(0.0, 0.15, size=total)
            )
    else:
        static = np.empty((total, 0), dtype=np.float32)

    # Nonlinear ground truth mean + heteroscedastic noise std.
    ret_ch = 3 if num_features >= 4 else 0
    recent_energy = np.mean(win[:, -4:, ret_ch] ** 2, axis=1)
    win_rms = np.log(np.mean(win[:, :, ret_ch] ** 2, axis=1) + 1e-4)
    recent_mean = np.mean(win[:, -4:, ret_ch], axis=1)

    if num_static > 0:
        short_long_diff = static[:, 0] - static[:, -1]
        y_mean = (
            -0.5
            + 0.65 * static[:, 0]
            + 0.25 * static[:, -1]
            + 0.40 * np.tanh(1.5 * short_long_diff)
            + 0.35 * (1.0 - np.exp(-0.8 * recent_energy))
            - 0.25 * recent_mean
        )
        log_noise_std = (
            -1.35 + 0.35 * np.tanh(short_long_diff) + 0.25 * np.log(recent_energy + 0.05)
        )
    else:
        short_energy = np.mean(win[:, -4:, ret_ch] ** 2, axis=1)
        early_energy = np.mean(win[:, :4, ret_ch] ** 2, axis=1)
        y_mean = (
            -0.4
            + 0.55 * win_rms
            + 0.90 * np.tanh(3.0 * (short_energy - early_energy))
            + 0.45 * (1.0 - np.exp(-0.9 * recent_energy))
            - 0.35 * recent_mean
        )
        log_noise_std = -1.25 + 0.35 * win_rms + 0.30 * np.log(recent_energy + 0.05)

    noise_std = np.exp(np.clip(log_noise_std, -2.5, 1.2))
    y = y_mean + noise_std * rng.normal(0.0, 1.0, size=total)

    win_t = torch.from_numpy(win)
    stat_t = torch.from_numpy(static) if num_static > 0 else None
    y_t = torch.from_numpy(y.astype(np.float32))
    var_t = torch.from_numpy((noise_std**2).astype(np.float32))

    s1 = n_train
    s2 = n_train + n_val
    return {
        "train_win": win_t[:s1],
        "train_static": None if stat_t is None else stat_t[:s1],
        "train_y": y_t[:s1],
        "val_win": win_t[s1:s2],
        "val_static": None if stat_t is None else stat_t[s1:s2],
        "val_y": y_t[s1:s2],
        "test_win": win_t[s2:],
        "test_static": None if stat_t is None else stat_t[s2:],
        "test_y": y_t[s2:],
        "test_true_var": var_t[s2:],
    }


def test_zero_backprop_dropout_optim_or_randomness_in_weight_space() -> None:
    """WSP module must never use .backward(), optimizers, Dropout, autograd, or RNG sampling."""
    source = WSP_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_names = {
        "Dropout",
        "optim",
        "Adam",
        "AdamW",
        "SGD",
        "backward",
        "requires_grad",
        "requires_grad_",
        "randn",
        "randn_like",
        "rand",
        "rand_like",
        "normal_",
        "uniform_",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "optim" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                assert "optim" not in node.module
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_names, f"forbidden attribute: {node.attr}"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_names, f"forbidden name: {node.id}"


def test_runtime_zero_backward_guard_and_deterministic_repeatability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WSP-0, WSP-1, and WSP-Patch never invoke Tensor.backward and are bit-identical across seeds."""

    def _forbid_backward(*args, **kwargs):
        raise AssertionError("WSP must never call Tensor.backward()")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)

    ds = _make_nonlinear_heteroscedastic_dataset(n_train=120, n_val=60, n_test=60, seed=7)
    static_names = ["log_rv_5", "log_gk_5", "log_semivar_15", "log_rv_30"]

    torch.manual_seed(101)
    m0_a = compile_domain_prior_weights(
        ds["train_win"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
    )
    m1_a = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
        method="wsp1",
    )
    m2_a = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
        method="wsp2",
    )
    mp_a, _ = patch_model_weights(m0_a, ds["val_win"], ds["val_y"], ds["val_static"])

    torch.manual_seed(9999)
    m0_b = compile_domain_prior_weights(
        ds["train_win"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
    )
    m1_b = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
        method="wsp1",
    )
    m2_b = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
        method="wsp2",
    )
    mp_b, _ = patch_model_weights(m0_b, ds["val_win"], ds["val_y"], ds["val_static"])

    for p_a, p_b in zip(m0_a.parameters(), m0_b.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_b, rtol=0.0, atol=0.0)
    for p_a, p_b in zip(m1_a.parameters(), m1_b.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_b, rtol=0.0, atol=0.0)
    for p_a, p_b in zip(m2_a.parameters(), m2_b.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_b, rtol=0.0, atol=0.0)
    for p_a, p_b in zip(mp_a.parameters(), mp_b.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_b, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("num_static", [0, 4])
def test_wsp0_domain_prior_valid_ood_monotonic_and_target_free(num_static: int) -> None:
    """WSP-0 compiles without target y, passes validate(), and preserves OOD epistemic monotonicity."""
    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=140, n_val=40, n_test=40, num_static=num_static, seed=11
    )
    static_names = (
        ["log_rv_5", "log_gk_5", "log_semivar_15", "dt_bars"] if num_static == 4 else None
    )
    model = compile_domain_prior_weights(
        ds["train_win"],
        ds["train_static"],
        hidden_sizes=(32, 16),
        feature_names=FEATURE_NAMES,
        static_names=static_names,
        horizon_bars=15,
    )
    model.validate()
    out = model.predict(ds["test_win"], ds["test_static"])
    assert torch.isfinite(out.mean).all()
    assert torch.all(out.aleatoric_variance > 0.0)
    assert torch.all(out.epistemic_variance > 0.0)
    assert torch.all(out.total_variance > out.aleatoric_variance)

    # Strict OOD epistemic monotonicity.
    anchor_w = ds["train_win"][0:1]
    dir_w = torch.ones_like(anchor_w)
    dir_w = dir_w / dir_w.norm()
    if num_static > 0:
        assert ds["train_static"] is not None
        anchor_s = ds["train_static"][0:1]
        dir_s = torch.ones_like(anchor_s)
        dir_s = dir_s / dir_s.norm()
    else:
        anchor_s = None
        dir_s = None

    epis = []
    for scale in (0.0, 2.0, 6.0, 15.0, 40.0):
        pred = model.predict(
            anchor_w + scale * dir_w,
            None if anchor_s is None else anchor_s + scale * dir_s,
        )
        epis.append(float(pred.epistemic_variance.item()))
    assert all(b > a for a, b in itertools.pairwise(epis)), f"non-monotonic OOD epistemic: {epis}"

    # VoV slopes must be strictly positive on return vov/jump channels.
    audit = audit_model_weights(model, feature_names=FEATURE_NAMES, static_names=static_names)
    assert audit.vov_head_weights is not None
    assert audit.vov_head_weights["vov:close_log_return"] > 0.0
    assert audit.vov_head_weights["max_jump:close_log_return"] > 0.0
    assert audit.summary_skip_mean_head_norm > 0.0


@pytest.mark.parametrize("num_static", [0, 4])
@pytest.mark.parametrize("hidden_sizes", [(32,), (48, 24), (24, 16, 8)])
def test_wsp1_recovers_nonlinear_heteroscedastic_truth(
    num_static: int,
    hidden_sizes: tuple[int, ...],
) -> None:
    """WSP-1 outperforms WSP-0 and constant Gaussian baseline sharply in NLL and Pearson r."""
    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=360,
        n_val=80,
        n_test=180,
        window_size=12,
        num_features=6,
        num_static=num_static,
        seed=23 + num_static,
    )
    static_names = (
        ["log_rv_5", "log_gk_5", "log_semivar_15", "log_rv_30"] if num_static == 4 else None
    )
    cfg = RunConfig(
        window_size=12,
        horizon=15,
        input_features=6,
        rv_horizons=(5, 30) if num_static == 4 else (),
        gk_horizons=(5,) if num_static == 4 else (),
        semivariance_horizons=(15,) if num_static == 4 else (),
        hidden_sizes=hidden_sizes,
    )

    m_wsp0 = compile_domain_prior_weights(
        ds["train_win"],
        ds["train_static"],
        config=cfg,
        static_names=static_names,
    )
    m_wsp1 = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        config=cfg,
        static_names=static_names,
    )
    m_wsp1.validate()

    out_0 = m_wsp0.predict(ds["test_win"], ds["test_static"])
    out_1 = m_wsp1.predict(ds["test_win"], ds["test_static"])

    test_y = ds["test_y"]
    train_y = ds["train_y"]
    const_mean = torch.full_like(test_y, float(train_y.mean().item()))
    const_var = torch.full_like(test_y, float(train_y.var(unbiased=False).clamp_min(1e-6).item()))

    nll_const = float(gaussian_nll(const_mean, const_var, test_y).item())
    nll_0 = float(gaussian_nll(out_0.mean, out_0.total_variance, test_y).item())
    nll_1 = float(gaussian_nll(out_1.mean, out_1.total_variance, test_y).item())

    r_1 = float(np.corrcoef(out_1.mean.numpy(), test_y.numpy())[0, 1])
    r_0 = float(np.corrcoef(out_0.mean.numpy(), test_y.numpy())[0, 1])

    assert nll_1 < nll_const - 0.15, f"expected WSP-1 ({nll_1}) << const ({nll_const})"
    assert nll_1 < nll_0 - 0.15, f"expected WSP-1 ({nll_1}) << WSP-0 ({nll_0})"
    assert r_1 > 0.70, f"expected strong Pearson r from WSP-1, got {r_1}"
    assert r_1 > r_0

    # Heteroscedastic aleatoric variance tracks true noise variance positively.
    var_corr = float(
        np.corrcoef(
            np.log(out_1.aleatoric_variance.numpy()),
            np.log(ds["test_true_var"].numpy()),
        )[0, 1]
    )
    assert var_corr > 0.25, f"expected positive log-variance correlation, got {var_corr}"


def test_wsp1_max_active_neurons_and_no_summary_skip() -> None:
    """WSP-1 respects max_active_neurons pruning and supports use_summary_skip=False."""
    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=200, n_val=60, n_test=80, window_size=10, num_static=0, seed=99
    )
    model = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        None,
        hidden_sizes=(32, 16),
        max_active_neurons=8,
        use_summary_skip=False,
    )
    model.validate()
    out = model.predict(ds["test_win"], None)
    assert torch.isfinite(out.mean).all()
    assert torch.all(out.total_variance > 0.0)

    # Excess neurons [8:] in bnn_layers[0] and [8:] in bnn_layers[1] must be zeroed.
    assert float(model.bnn_layers[0].weight_mu[8:].abs().max().item()) == 0.0
    assert float(model.bnn_layers[1].weight_mu[8:].abs().max().item()) == 0.0

    audit = audit_model_weights(model)
    assert isinstance(audit, WeightAuditReport)
    assert audit.summary_skip_output_weight_norm == 0.0
    assert audit.vov_head_weights is None
    assert audit.vov_head_intercept is None
    assert audit.total_parameters == model.count_parameters()
    assert audit.total_kl_divergence == pytest.approx(float(model.kl_divergence().item()), rel=1e-6)


def test_audit_model_weights_invariants_and_dead_neuron_detection() -> None:
    """audit_model_weights accurately measures parameter counts, SVD rank, SNR quantiles, and KL."""
    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=120, n_val=40, n_test=40, num_static=4, seed=5
    )
    model = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        max_active_neurons=10,
    )
    report = audit_model_weights(model)
    assert report.total_parameters == model.count_parameters()
    assert sum(la.parameter_count for la in report.layers) == report.total_parameters
    assert sum(report.kl_by_module.values()) == pytest.approx(
        float(model.kl_divergence().item()), rel=1e-6
    )

    for la in report.layers:
        max_rank = min(la.in_features, la.out_features)
        assert 0.0 <= la.effective_svd_rank <= max_rank + 1e-6
        assert 0 <= la.dead_neuron_count <= la.out_features
        assert 0.0 <= la.dead_neuron_fraction <= 1.0
        q = la.snr_quantiles
        assert q["p10"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p90"]

    # Layer 0 has neurons [10..23] zeroed -> at least 14 dead neurons detected.
    assert report.layers[0].dead_neuron_count >= 14
    assert report.hidden_dead_neuron_count >= 14
    assert len(report.top_summary_channels) > 0
    assert len(report.top_input_channels) > 0
    assert report.vov_head_weights is not None
    assert report.vov_head_intercept is not None


@pytest.mark.parametrize("num_static", [0, 4])
@pytest.mark.parametrize("use_summary_skip", [True, False])
def test_wsp_patch_fixes_bias_miscalibration_and_prunes_dead_neurons(
    num_static: int,
    use_summary_skip: bool,
) -> None:
    """WSP-Patch surgically prunes dead neurons, zeros bias, and improves val + test NLL."""
    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=260,
        n_val=120,
        n_test=140,
        window_size=10,
        num_features=6,
        num_static=num_static,
        seed=77 + num_static,
    )
    compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        use_summary_skip=use_summary_skip,
    )

    # Deliberately corrupt the model: add mean bias, shrink variance severely, inject low-SNR neurons.
    corrupted = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        use_summary_skip=use_summary_skip,
    )
    with torch.no_grad():
        if corrupted.summary_skip is not None:
            corrupted.summary_skip.bias_mu[0] += 1.75
        else:
            corrupted.bnn_layers[-1].bias_mu[0] += 1.75
        if corrupted.vov_head is not None:
            corrupted.vov_head.bias_mu[0] -= 4.5
            corrupted.vov_head.weight_mu.zero_()
        else:
            corrupted.bnn_layers[-1].bias_mu[1] -= 4.5

        # Inject 6 noisy low-SNR dead neurons in bnn_layers[0].
        l0 = corrupted.bnn_layers[0]
        l0.weight_mu[-6:, :] = 1e-3
        l0.weight_rho[-6:, :] = -1.5  # std ~ 0.20 >> mu ~ 1e-3 -> SNR << 0.5
        corrupted.bnn_layers[1].weight_mu[:, -6:] = 1e-3

    corrupted_snapshot = [p.detach().clone() for p in corrupted.parameters()]

    out_val_before = corrupted.predict(ds["val_win"], ds["val_static"])
    out_test_before = corrupted.predict(ds["test_win"], ds["test_static"])
    val_nll_before = float(
        gaussian_nll(out_val_before.mean, out_val_before.total_variance, ds["val_y"]).item()
    )
    test_nll_before = float(
        gaussian_nll(out_test_before.mean, out_test_before.total_variance, ds["test_y"]).item()
    )

    patched, patch_report = patch_model_weights(
        corrupted,
        ds["val_win"],
        ds["val_y"],
        ds["val_static"],
        prune_snr_threshold=0.5,
        calibrate_mean_bias=True,
        calibrate_variance=True,
    )
    patched.validate()
    assert isinstance(patch_report, WeightPatchReport)

    # Original model must remain untouched (deep-copied).
    for p_now, p_snap in zip(corrupted.parameters(), corrupted_snapshot, strict=True):
        torch.testing.assert_close(p_now, p_snap, rtol=0.0, atol=0.0)

    assert patch_report.pruned_neurons >= 6
    assert 0 < patch_report.modified_parameter_count < patch_report.total_parameter_count
    assert 0.0 < patch_report.modified_parameter_fraction < 1.0
    assert patch_report.val_nll_before == pytest.approx(val_nll_before, rel=1e-6)
    assert patch_report.val_nll_after < patch_report.val_nll_before - 0.5
    assert patch_report.val_nll_improvement > 0.5

    out_val_after = patched.predict(ds["val_win"], ds["val_static"])
    val_resid_mean = float((ds["val_y"] - out_val_after.mean).mean().item())
    assert abs(val_resid_mean) < 1e-4

    out_test_after = patched.predict(ds["test_win"], ds["test_static"])
    test_nll_after = float(
        gaussian_nll(out_test_after.mean, out_test_after.total_variance, ds["test_y"]).item()
    )
    assert test_nll_after < test_nll_before - 0.5


@pytest.mark.parametrize("use_swim", [True, False])
def test_wsp2_zero_dead_neurons_high_active_snr_compact_kl_and_ood(use_swim: bool) -> None:
    """WSP-2 eliminates dead hidden neurons, keeps active SNR >= 1.5, cuts KL, and keeps OOD monotonic."""
    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=320,
        n_val=120,
        n_test=160,
        window_size=12,
        num_features=6,
        num_static=4,
        seed=53,
    )
    static_names = ["log_rv_5", "log_gk_5", "log_semivar_15", "log_rv_30"]

    with pytest.raises(ValueError, match="method"):
        compile_analytical_weights(
            ds["train_win"],
            ds["train_y"],
            ds["train_static"],
            hidden_sizes=(24, 12),
            static_names=static_names,
            method="invalid_method",
        )

    m_wsp1 = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
        method="wsp1",
    )
    m_wsp2 = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        hidden_sizes=(24, 12),
        static_names=static_names,
        method="wsp2",
        use_swim=use_swim,
    )
    m_wsp2.validate()

    aud1 = audit_model_weights(m_wsp1)
    aud2 = audit_model_weights(m_wsp2)
    assert aud2.hidden_dead_neuron_count == 0
    assert aud2.total_kl_divergence < 0.25 * aud1.total_kl_divergence

    # Active weights in compiled hidden layers must have well-separated SNR >= 1.5.
    for layer in m_wsp2.bnn_layers[:-1]:
        sigma = torch.nn.functional.softplus(layer.weight_rho) + layer.std_floor
        snr = layer.weight_mu.abs() / sigma.clamp_min(1e-8)
        active = snr[layer.weight_mu.abs() > 1e-6]
        assert active.numel() > 0
        assert float(active.min().item()) >= 1.5

    out_base = m_wsp2.predict(ds["test_win"], ds["test_static"])
    out_10x = m_wsp2.predict(ds["test_win"] * 10.0, ds["test_static"] * 10.0)
    out_20x = m_wsp2.predict(ds["test_win"] * 20.0, ds["test_static"] * 20.0)
    epi_1x = float(out_base.epistemic_variance.mean().item())
    epi_10x = float(out_10x.epistemic_variance.mean().item())
    epi_20x = float(out_20x.epistemic_variance.mean().item())
    assert epi_1x < epi_10x < epi_20x

    test_nll = float(gaussian_nll(out_base.mean, out_base.total_variance, ds["test_y"]).item())
    assert math.isfinite(test_nll)
    assert test_nll < 1.2


def test_wsp2_two_layer_circuits_outgoing_connectivity_compact_kl_and_backend_parity() -> None:
    """WSP-2 2-layer circuits keep 0 dead in/out neurons, compact KL, and <1e-4 backend parity."""
    from bayesian_neural.core.mlx_backend import MlxBNN, MlxModelConfig, is_mlx_available
    from bayesian_neural.core.native_backend import NativePfpEngine, is_native_available

    ds = _make_nonlinear_heteroscedastic_dataset(
        n_train=240,
        n_val=60,
        n_test=80,
        window_size=61,
        num_features=6,
        num_static=4,
        seed=62,
    )
    cfg = RunConfig(
        window_size=61,
        horizon=15,
        input_features=6,
        rv_horizons=(5, 30),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        hidden_sizes=(64, 32),
    )
    static_names = ["log_rv_5", "log_gk_5", "log_semivar_15", "log_rv_30"]
    model = compile_analytical_weights(
        ds["train_win"],
        ds["train_y"],
        ds["train_static"],
        config=cfg,
        static_names=static_names,
        method="wsp2",
        use_swim=True,
    )
    model.validate()

    aud = audit_model_weights(model, static_names=static_names)
    assert aud.hidden_dead_neuron_count == 0
    total_weights = sum(la.in_features * la.out_features for la in aud.layers)
    kl_per_weight = aud.total_kl_divergence / float(total_weights)
    assert 0.05 <= kl_per_weight <= 0.45, f"unexpected kl_per_weight={kl_per_weight}"

    # Verify both Layer 0 and Layer 1 have non-dead outgoing connectivity into the next layer.
    for idx in range(len(model.bnn_layers) - 1):
        next_layer = model.bnn_layers[idx + 1]
        next_w_mu = next_layer.weight_mu.detach()
        next_w_std, _ = next_layer.posterior_std()
        col_l2 = torch.linalg.vector_norm(next_w_mu, dim=0)
        col_max_snr = (next_w_mu.abs() / next_w_std.clamp_min(1e-8)).amax(dim=0)
        assert torch.all(col_l2 >= 1e-2), f"layer {idx} has dead outgoing L2 column"
        assert torch.all(col_max_snr >= 1.0), f"layer {idx} has dead outgoing SNR column"

    assert aud.layers[1].effective_svd_rank > 2.0

    with torch.inference_mode():
        pt_out = model(ds["test_win"], ds["test_static"])
        assert float(pt_out.epistemic_variance.mean().item()) > 0.0
        ood_10x = model(ds["test_win"] * 10.0, ds["test_static"] * 10.0)
        assert float(ood_10x.epistemic_variance.mean().item()) > float(
            pt_out.epistemic_variance.mean().item()
        )

    if is_native_available():
        eng = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=len(ds["test_win"]))
        try:
            nat_out = eng.predict_numpy(ds["test_win"].numpy(), ds["test_static"].numpy())
        finally:
            eng.close()
        assert np.max(np.abs(nat_out.mean - pt_out.mean.numpy())) < 1e-4
        assert np.max(np.abs(nat_out.total_variance - pt_out.total_variance.numpy())) < 1e-4

    if is_mlx_available():
        import mlx.core as mx

        mlx_m = MlxBNN(MlxModelConfig.from_run_config(cfg), seed=0)
        mlx_m.load_state_dict(model.state_dict())
        mx_out = mlx_m.predict(
            mx.array(ds["test_win"].numpy()),
            mx.array(ds["test_static"].numpy()),
        )
        mx.eval(mx_out.mean, mx_out.total_variance)
        assert np.max(np.abs(np.array(mx_out.mean) - pt_out.mean.numpy())) < 1e-4
        assert (
            np.max(np.abs(np.array(mx_out.total_variance) - pt_out.total_variance.numpy())) < 1e-4
        )
