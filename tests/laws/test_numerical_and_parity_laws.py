"""Eternal laws: Part C numerical conditioning, quadrature, and cross-backend parity."""

from __future__ import annotations

import inspect
import math
from decimal import Decimal, getcontext
from typing import Any

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from bayesian_neural.core import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianReturnModel,
    RunConfig,
    is_backend_available,
    lognormal_aleatoric_moments,
    npn_moments,
    npn_moments_and_offdiag_utri,
    npn_offdiag_covariance,
)
from bayesian_neural.engine import (
    LogVarianceCalibrator,
    apply_log_variance_calibrator,
    fit_log_variance_calibrator,
)

_VARIANCE_SCALE_GRID: tuple[float, ...] = (1e-12, 1e-8, 1e-4, 1.0, 1e4, 1e8)


def _rel_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / abs(expected)


def _exact_identical_npn_variance(v: float, *, q: float = 2.0, tau: float = 1.0) -> float:
    """High-precision oracle for Var(f(Z)) = q^2 * [(1 + 2*tau*v)^(-1/2) - (1 + tau*v)^(-1)]."""
    getcontext().prec = 80
    dv = Decimal(str(v))
    dq = Decimal(str(q))
    dtau = Decimal(str(tau))
    tv = dtau * dv
    term1 = (Decimal(1) + Decimal(2) * tv) ** Decimal("-0.5")
    term2 = (Decimal(1) + tv) ** Decimal("-1")
    return float((dq * dq) * (term1 - term2))


def _stable_sigmoid(u: float) -> float:
    if u >= 0.0:
        return 1.0 / (1.0 + math.exp(-u))
    eu = math.exp(u)
    return eu / (1.0 + eu)


def _aleatoric_integrand(u: float, *, log_min: float, log_range: float, var_floor: float) -> float:
    return var_floor + math.exp(log_min + log_range * _stable_sigmoid(u))


def _quad_aleatoric_oracle(
    m: float,
    v: float,
    *,
    log_min: float = LOG_VARIANCE_MIN,
    log_range: float = LOG_VARIANCE_RANGE,
    var_floor: float = 1e-6,
) -> float:
    if v == 0.0:
        return _aleatoric_integrand(m, log_min=log_min, log_range=log_range, var_floor=var_floor)
    sv = math.sqrt(v)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    transition = -m / sv
    points = [transition] if -12.0 < transition < 12.0 else None
    val, _ = quad(
        lambda z: (
            _aleatoric_integrand(
                m + sv * z, log_min=log_min, log_range=log_range, var_floor=var_floor
            )
            * math.exp(-0.5 * z * z)
            * inv_sqrt_2pi
        ),
        -12.0,
        12.0,
        points=points,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )
    return float(val)


def _aleatoric_right_deriv_at_zero(
    m: float, *, log_min: float = LOG_VARIANCE_MIN, log_range: float = LOG_VARIANCE_RANGE
) -> float:
    """Exact right derivative d/dv E[g(m + sqrt(v)*Z)]|_{v=0+} = 0.5 * g''(m)."""
    p = _stable_sigmoid(m)
    dp = p * (1.0 - p)
    g_val = math.exp(log_min + log_range * p)
    g_second = g_val * log_range * dp * (log_range * dp + (1.0 - 2.0 * p))
    return 0.5 * g_second


def _call_mlx_aleatoric(
    mx: Any,
    kernels_mod: Any,
    raw_mean: Any,
    raw_var: Any,
    *,
    variance_floor: float,
    use_metal: bool,
) -> Any:
    fn = kernels_mod._lognormal_aleatoric_moments_mx
    params = inspect.signature(fn).parameters
    if "z11_nodes" in params or "z_nodes" in params or len(params) >= 5:
        z_np = getattr(kernels_mod, "_GH20_Z_NP", getattr(kernels_mod, "_GH11_Z_NP", None))
        w_np = getattr(kernels_mod, "_GH20_PROB_NP", getattr(kernels_mod, "_GH11_PROB_NP", None))
        if z_np is None or w_np is None:
            gh_x, gh_w = np.polynomial.hermite.hermgauss(20)
            z_np = (gh_x * math.sqrt(2.0)).astype(np.float32)
            w_np = (gh_w / math.sqrt(math.pi)).astype(np.float32)
        return fn(
            mx,
            raw_mean,
            raw_var,
            mx.array(z_np, dtype=mx.float32),
            mx.array(w_np, dtype=mx.float32),
            variance_floor=variance_floor,
            use_metal=use_metal,
        )
    return fn(mx, raw_mean, raw_var, variance_floor=variance_floor, use_metal=use_metal)


def test_identical_coordinate_bivariate_covariance_1e_12_to_1e8() -> None:
    """Cov(f(Z), f(Z)) == Var(f(Z)) across 1e-12..1e8 on PyTorch, MLX, and Native C11."""
    oracles = {v: _exact_identical_npn_variance(v, q=2.0, tau=1.0) for v in _VARIANCE_SCALE_GRID}

    # 1) PyTorch (float32 and float64): full off-diag covariance and upper-triangular fused kernel.
    idx_i = torch.tensor([0], dtype=torch.long)
    idx_j = torch.tensor([1], dtype=torch.long)
    for dtype in (torch.float32, torch.float64):
        for v in _VARIANCE_SCALE_GRID:
            oracle = oracles[v]
            mean = torch.zeros((1, 2), dtype=dtype)
            diag_var = torch.full((1, 2), v, dtype=dtype)
            cov_mat = torch.full((1, 2, 2), v, dtype=dtype)
            cov_full = npn_offdiag_covariance(mean, diag_var, cov_mat, q=2.0, tau=1.0, alpha=0.0)
            assert _rel_error(float(cov_full[0, 0, 1].item()), oracle) < 1e-4
            assert _rel_error(float(cov_full[0, 1, 0].item()), oracle) < 1e-4

            cov_utri_in = torch.full((1, 1), v, dtype=dtype)
            _, out_var, cov_utri = npn_moments_and_offdiag_utri(
                mean, diag_var, cov_utri_in, idx_i, idx_j, r=1.0, q=2.0, tau=1.0, alpha=0.0
            )
            v0 = float(out_var[0, 0].item())
            v1 = float(out_var[0, 1].item())
            c01 = float(cov_utri[0, 0].item())
            assert _rel_error(v0, oracle) < 1e-4
            assert _rel_error(v1, oracle) < 1e-4
            assert _rel_error(c01, oracle) < 1e-4
            assert _rel_error(c01, v0) < 1e-4

    # 2) MLX (CPU and Metal, if available).
    if is_backend_available("mlx"):
        import mlx.core as mx

        from bayesian_neural.core.mlx.kernels import _npn_moments_and_offdiag_utri_mx

        metal_modes = (False, True) if mx.metal.is_available() else (False,)
        ii_mx = mx.array([0], dtype=mx.int32)
        jj_mx = mx.array([1], dtype=mx.int32)
        for use_metal in metal_modes:
            for v in _VARIANCE_SCALE_GRID:
                oracle = oracles[v]
                m_mx = mx.zeros((1, 2), dtype=mx.float32)
                dv_mx = mx.full((1, 2), v, dtype=mx.float32)
                cz_mx = mx.full((1, 1), v, dtype=mx.float32)
                _, ov_mx, co_mx = _npn_moments_and_offdiag_utri_mx(
                    mx,
                    m_mx,
                    dv_mx,
                    cz_mx,
                    ii_mx,
                    jj_mx,
                    r=1.0,
                    q=2.0,
                    tau=1.0,
                    alpha=0.0,
                    use_metal=use_metal,
                )
                mx.eval(ov_mx, co_mx)
                v0 = float(ov_mx[0, 0])
                v1 = float(ov_mx[0, 1])
                c01 = float(co_mx[0, 0])
                assert _rel_error(v0, oracle) < 1e-4
                assert _rel_error(v1, oracle) < 1e-4
                assert _rel_error(c01, oracle) < 1e-4
                assert _rel_error(c01, v0) < 1e-4

    # 3) Native C11 (if available): isolate Cov(f(Z), f(Z)) via a 2-hidden-unit 2-layer engine.
    if is_backend_available("native"):
        from bayesian_neural.core.native_backend import NativePfpEngine

        def _make_native_probe(w1_row0: list[float]) -> NativePfpEngine:
            eng = NativePfpEngine(
                window_size=1,
                num_features=1,
                num_static=0,
                hidden_sizes=(2,),
                use_summary_skip=False,
                std_floor=1e-20,
                variance_floor=1e-6,
                stein_alpha=0.0,
                input_leak=0.0,
            )
            eng.set_layer_weights(
                0,
                np.array([[1.0], [1.0]], dtype=np.float32),
                np.full((2, 1), -100.0, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.full(2, -100.0, dtype=np.float32),
            )
            eng.set_layer_weights(
                1,
                np.array([w1_row0, [0.0, 0.0]], dtype=np.float32),
                np.full((2, 2), -100.0, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.full(2, -100.0, dtype=np.float32),
            )
            eng.finalize_weights()
            return eng

        eng_single = _make_native_probe([1.0, 0.0])
        eng_sum = _make_native_probe([1.0, 1.0])
        eng_diff = _make_native_probe([1.0, -1.0])
        x_zero = np.zeros((1, 1, 1), dtype=np.float32)
        try:
            for v in _VARIANCE_SCALE_GRID:
                oracle = oracles[v]
                w_var = np.full((1, 1, 1), v, dtype=np.float32)
                var_f = float(
                    eng_single.predict_numpy(x_zero, window_variance=w_var).epistemic_variance[0]
                )
                epi_sum = float(
                    eng_sum.predict_numpy(x_zero, window_variance=w_var).epistemic_variance[0]
                )
                epi_diff = float(
                    eng_diff.predict_numpy(x_zero, window_variance=w_var).epistemic_variance[0]
                )
                cov_f = 0.5 * epi_sum - var_f
                assert _rel_error(var_f, oracle) < 1e-4
                assert _rel_error(cov_f, oracle) < 1e-4
                assert _rel_error(cov_f, var_f) < 1e-4
                assert abs(epi_diff) <= 1e-4 * var_f
        finally:
            eng_single.close()
            eng_sum.close()
            eng_diff.close()


def test_metal_small_variance_fwd_and_vjp_relative_error() -> None:
    """MLX Metal NPN forward variance (~2e-8) and d(var)/dv match float64 PyTorch oracle."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("MLX Metal is not available")

    from bayesian_neural.core.mlx.kernels import (
        _npn_moments_and_offdiag_utri_mx,
        _npn_moments_mx,
    )

    m_ref = torch.tensor([0.0], dtype=torch.float64)
    v_ref = torch.tensor([1e-4], dtype=torch.float64, requires_grad=True)
    _, out_var_ref = npn_moments(m_ref, v_ref, r=1.0, q=2.0, tau=1.0, alpha=0.0)
    (dvar_dv_ref,) = torch.autograd.grad(out_var_ref.sum(), v_ref)
    expected_var = float(out_var_ref.item())
    expected_grad = float(dvar_dv_ref.item())
    assert expected_var > 1e-8
    assert expected_grad > 1e-4

    m_mx = mx.array([0.0], dtype=mx.float32)
    v_mx = mx.array([1e-4], dtype=mx.float32)

    def _npn1d_var(v_in: Any) -> Any:
        _, ov = _npn_moments_mx(mx, m_mx, v_in, r=1.0, q=2.0, tau=1.0, alpha=0.0, use_metal=True)
        return mx.sum(ov)

    val_1d, grad_1d = mx.value_and_grad(_npn1d_var)(v_mx)
    mx.eval(val_1d, grad_1d)
    assert float(val_1d) > 0.0
    assert _rel_error(float(val_1d), expected_var) < 1e-3
    assert float(grad_1d[0]) > 0.0
    assert _rel_error(float(grad_1d[0]), expected_grad) < 1e-3

    # Also verify fused 2-coord offdiag Metal kernel forward + VJP at v=1e-4.
    m2_mx = mx.zeros((1, 2), dtype=mx.float32)
    v2_mx = mx.full((1, 2), 1e-4, dtype=mx.float32)
    ii_mx = mx.array([0], dtype=mx.int32)
    jj_mx = mx.array([1], dtype=mx.int32)

    def _npn_offdiag_sum(v_in: Any) -> Any:
        # Couple off-diagonal correlation rho*sqrt(v0*v1) directly to v_in (here c = 0.5*(v0+v1))
        # so the sum of diagonal and off-diagonal variances represents a correlated 2-unit layer.
        c_linked = (0.5 * (v_in[:, 0] + v_in[:, 1])).reshape(1, 1)
        _, ov, co = _npn_moments_and_offdiag_utri_mx(
            mx,
            m2_mx,
            v_in,
            c_linked,
            ii_mx,
            jj_mx,
            r=1.0,
            q=2.0,
            tau=1.0,
            alpha=0.0,
            use_metal=True,
        )
        return ov[0, 0] + ov[0, 1] + 2.0 * co[0, 0]

    val_off, grad_off = mx.value_and_grad(_npn_offdiag_sum)(v2_mx)
    mx.eval(val_off, grad_off)
    assert float(val_off) > 0.0
    assert _rel_error(float(val_off), 4.0 * expected_var) < 1e-3
    assert _rel_error(float(mx.sum(grad_off)), 4.0 * expected_grad) < 1e-3


def test_gh20_accuracy_high_variance_and_zero_plus_derivative() -> None:
    """GH20 + small-v Taylor matches quad oracle, v->inf limit, and right derivative at v=0+."""
    log_min = LOG_VARIANCE_MIN
    log_range = LOG_VARIANCE_RANGE
    var_floor = 1e-6

    m_grid = (-6.0, -2.0, 0.0, 2.0, 6.0)
    v_grid = (0.0, 1e-10, 1e-8, 1e-4, 1.0, 10.0, 100.0, 1e4)
    quad_oracles = {
        (m, v): _quad_aleatoric_oracle(
            m, v, log_min=log_min, log_range=log_range, var_floor=var_floor
        )
        for m in m_grid
        for v in v_grid
    }

    # 1) Quadrature accuracy vs scipy.integrate.quad across (m, v) in float32 & float64.
    for dtype in (torch.float32, torch.float64):
        ms = torch.tensor([m for m in m_grid for _ in v_grid], dtype=dtype)
        vs = torch.tensor([v for _ in m_grid for v in v_grid], dtype=dtype)
        ale, var_log_var = lognormal_aleatoric_moments(
            ms,
            vs,
            log_min=log_min,
            log_range=log_range,
            variance_floor=var_floor,
            return_var_log_var=True,
        )
        assert torch.isfinite(ale).all()
        assert torch.isfinite(var_log_var).all()
        assert torch.all(var_log_var >= 0.0)

        for idx, (m, v) in enumerate((m_val, v_val) for m_val in m_grid for v_val in v_grid):
            rel = _rel_error(float(ale[idx].item()), quad_oracles[(m, v)])
            if v <= 1.0:
                assert rel < 1e-4, f"dtype={dtype}, m={m}, v={v}, rel={rel}"
            elif v == 10.0:
                assert rel < 0.04, f"dtype={dtype}, m={m}, v={v}, rel={rel}"
            elif v == 100.0:
                assert rel < 0.16, f"dtype={dtype}, m={m}, v={v}, rel={rel}"
            else:
                assert rel < 0.08, f"dtype={dtype}, m={m}, v={v}, rel={rel}"

    # 2) v -> infinity asymptotic limit at m = 0, v = 1e4: (exp(-6) + exp(4)) / 2 = 27.3003...
    asymp_oracle = var_floor + 0.5 * (math.exp(log_min) + math.exp(log_min + log_range))
    for dtype in (torch.float32, torch.float64):
        ale_inf, _ = lognormal_aleatoric_moments(
            torch.tensor([0.0], dtype=dtype),
            torch.tensor([1e4], dtype=dtype),
            log_min=log_min,
            log_range=log_range,
            variance_floor=var_floor,
        )
        assert _rel_error(float(ale_inf[0].item()), asymp_oracle) < 1e-2

    # 3) Exact analytical right derivative d(aleatoric)/dv at v=0.0 and v=1e-9 (PyTorch).
    deriv_oracles = [
        _aleatoric_right_deriv_at_zero(m, log_min=log_min, log_range=log_range) for m in m_grid
    ]
    assert all(abs(d) > 1e-5 for d in deriv_oracles)

    for dtype in (torch.float32, torch.float64):
        m_t = torch.tensor(m_grid, dtype=dtype)
        for v_probe in (0.0, 1e-9):
            v_t = torch.full((len(m_grid),), v_probe, dtype=dtype, requires_grad=True)
            ale_p, _ = lognormal_aleatoric_moments(
                m_t,
                v_t,
                log_min=log_min,
                log_range=log_range,
                variance_floor=var_floor,
            )
            (grad_v,) = torch.autograd.grad(ale_p.sum(), v_t)
            for idx, expected_d in enumerate(deriv_oracles):
                assert _rel_error(float(grad_v[idx].item()), expected_d) < 1e-4

    # 4) MLX parity (CPU and Metal, if available): asymptotic limit & right derivative at v=0, 1e-9.
    if is_backend_available("mlx"):
        import mlx.core as mx

        from bayesian_neural.core.mlx import kernels as mlx_kernels

        metal_modes = (False, True) if mx.metal.is_available() else (False,)
        m_mx = mx.array(m_grid, dtype=mx.float32)
        for use_metal in metal_modes:
            ale_inf_mx = _call_mlx_aleatoric(
                mx,
                mlx_kernels,
                mx.array([0.0], dtype=mx.float32),
                mx.array([1e4], dtype=mx.float32),
                variance_floor=var_floor,
                use_metal=use_metal,
            )
            mx.eval(ale_inf_mx)
            assert _rel_error(float(ale_inf_mx[0]), asymp_oracle) < 1e-2

            for v_probe in (0.0, 1e-9):
                v_mx = mx.full((len(m_grid),), v_probe, dtype=mx.float32)

                def _sum_ale(v_in: Any, *, _metal: bool = use_metal) -> Any:
                    out = _call_mlx_aleatoric(
                        mx,
                        mlx_kernels,
                        m_mx,
                        v_in,
                        variance_floor=var_floor,
                        use_metal=_metal,
                    )
                    return mx.sum(out)

                grad_v_mx = mx.grad(_sum_ale)(v_mx)
                mx.eval(grad_v_mx)
                for idx, expected_d in enumerate(deriv_oracles):
                    assert _rel_error(float(grad_v_mx[idx]), expected_d) < 1e-4


def test_composite_delta_method_opposite_channels_cancels_to_zero() -> None:
    """Opposite summary_skip channels cancel input variance; |x| > 1e4 has 0 leak derivative."""
    model = BayesianReturnModel(
        window_size=1,
        num_features=1,
        num_static_features=0,
        hidden_sizes=(8,),
        use_summary_skip=True,
        std_floor=1e-12,
        rho_init=-40.0,
        stein_alpha=0.0,
        input_leak=0.05,
    )
    with torch.no_grad():
        out_layer = model.bnn_layers[-1]
        out_layer.weight_mu.zero_()
        out_layer.bias_mu.zero_()
        assert model.summary_skip is not None
        model.summary_mean.zero_()
        model.summary_whiten.copy_(torch.eye(3, dtype=model.summary_whiten.dtype))
        # summary channels for (W=1, D=1) are [win_mean, win_log_rms, win_latest];
        # win_mean == win_latest identically, so [+1, 0, -1] must cancel input variance to 0.
        model.summary_skip.weight_mu.zero_()
        model.summary_skip.bias_mu.zero_()
        model.summary_skip.weight_mu[0, 0] = 1.0
        model.summary_skip.weight_mu[0, 2] = -1.0
    model.eval()

    win = torch.tensor([[[0.0]], [[1.5]], [[-2.0]]], dtype=torch.float32)
    win_var = torch.full_like(win, 0.5)
    out_det = model.predict(win, input_variance=None)
    out_unc = model.predict(win, input_variance=win_var)
    input_epi_contrib = out_unc.epistemic_variance - out_det.epistemic_variance
    assert torch.all(input_epi_contrib.abs() < 1e-10)
    assert torch.all(out_unc.epistemic_variance < 1e-10)

    # Leak derivative check: _bound_inputs clamps at [-1e4, 1e4], so derivative at |x| = 2e4 is 0.0.
    trunk = BayesianReturnModel(
        window_size=1,
        num_features=1,
        num_static_features=0,
        hidden_sizes=(8,),
        use_summary_skip=False,
        std_floor=1e-12,
        rho_init=-40.0,
        stein_alpha=0.0,
        input_leak=0.05,
    )
    trunk.eval()

    x_far = torch.tensor([[[2.0e4]], [[-2.0e4]]], dtype=torch.float32)
    v_far = torch.ones_like(x_far)
    far_det = trunk.predict(x_far, input_variance=None)
    far_unc = trunk.predict(x_far, input_variance=v_far)
    assert torch.all((far_unc.epistemic_variance - far_det.epistemic_variance).abs() < 1e-10)

    # Control inside (-1e4, 1e4): derivative is nonzero so input variance increases epistemic_variance.
    x_in = torch.zeros((1, 1, 1), dtype=torch.float32)
    v_in = torch.ones_like(x_in)
    in_det = trunk.predict(x_in, input_variance=None)
    in_unc = trunk.predict(x_in, input_variance=v_in)
    assert float((in_unc.epistemic_variance - in_det.epistemic_variance).item()) > 1e-5


def test_no_rv_horizons_empty_sets_explicit_zero_vov_dim() -> None:
    """Empty rv_horizons with nonzero gk_horizons sets num_rv_static_features=0 across backends."""
    cfg = RunConfig(rv_horizons=(), gk_horizons=(15,))
    mcfg = cfg.model_config
    assert mcfg.static_features == 1
    assert mcfg.num_rv_static_features == 0

    expected_vov_dim = 2 * mcfg.dynamic_features

    # 1) PyTorch
    pt_model = BayesianReturnModel(
        window_size=mcfg.window_size,
        num_features=mcfg.dynamic_features,
        num_static_features=mcfg.static_features,
        num_rv_static_features=mcfg.num_rv_static_features,
        hidden_sizes=mcfg.hidden_sizes,
        use_summary_skip=mcfg.use_summary_skip,
        stein_alpha=mcfg.stein_alpha,
        input_leak=mcfg.input_leak,
        prior_std=mcfg.prior_std,
        rho_init=mcfg.rho_init,
        std_floor=mcfg.std_floor,
        variance_floor=mcfg.variance_floor,
    )
    assert pt_model.num_rv_static_features == 0
    assert pt_model.vov_head is not None
    assert pt_model.vov_head.in_features == expected_vov_dim
    win_np = np.zeros((2, mcfg.window_size, mcfg.dynamic_features), dtype=np.float32)
    stat_np = np.zeros((2, mcfg.static_features), dtype=np.float32)
    pre_pt = pt_model.precompute_inputs(torch.from_numpy(win_np), torch.from_numpy(stat_np))
    assert pre_pt.vov_x is not None
    assert pre_pt.vov_x.shape == (2, expected_vov_dim)

    # 2) MLX (if available)
    if is_backend_available("mlx"):
        from bayesian_neural.core.mlx.model import MlxBNN, MlxModelConfig

        for src_cfg in (cfg, mcfg):
            mlx_cfg = MlxModelConfig.from_run_config(src_cfg)
            assert mlx_cfg.num_rv_static_features == 0
            assert mlx_cfg.resolved_rv_static_features == 0
            assert mlx_cfg.vov_dim == expected_vov_dim
        mlx_model = MlxBNN(MlxModelConfig.from_run_config(cfg))
        assert tuple(mlx_model.params["vov_w_mu"].shape) == (1, expected_vov_dim)

    # 3) Native C11 (if available)
    if is_backend_available("native"):
        from bayesian_neural.core.native_backend import NativePfpEngine

        eng_direct = NativePfpEngine(
            window_size=mcfg.window_size,
            num_features=mcfg.dynamic_features,
            num_static=mcfg.static_features,
            num_rv_static=mcfg.num_rv_static_features,
            hidden_sizes=mcfg.hidden_sizes,
            use_summary_skip=mcfg.use_summary_skip,
            std_floor=mcfg.std_floor,
            variance_floor=mcfg.variance_floor,
            stein_alpha=mcfg.stein_alpha,
            input_leak=mcfg.input_leak,
        )
        eng_from_pt = NativePfpEngine.from_pytorch_model(pt_model)
        try:
            assert eng_direct.num_rv_static == 0
            assert eng_direct.vov_dim == expected_vov_dim
            assert eng_from_pt.num_rv_static == 0
            assert eng_from_pt.vov_dim == expected_vov_dim
        finally:
            eng_direct.close()
            eng_from_pt.close()


def test_log_variance_calibrator_exact_gradient_finite_diff() -> None:
    """fit_log_variance_calibrator recovers (a, b) with FD-verified optimality at extreme scales."""
    regimes: tuple[tuple[str, np.ndarray, float, float], ...] = (
        ("moderate", np.linspace(-6.0, 2.0, 32), 0.8, 1.55),
        ("extreme_pos_80", np.linspace(75.0, 85.0, 32), 0.4, 0.6),
        ("extreme_neg_80", np.linspace(-85.0, -75.0, 32), -0.3, 0.6),
        (
            "mixed_neg_pos_80",
            np.concatenate([np.linspace(-82.0, -72.0, 20), np.linspace(72.0, 82.0, 20)]),
            0.25,
            0.5,
        ),
    )

    for label, base_log_v, a_true, b_true in regimes:
        # Deterministic paired heteroscedastic targets with E[(y - mu)^2 | log_v] == exp(a + b * log_v).
        log_v = np.repeat(base_log_v, 2)
        var = np.exp(log_v)
        v_true = np.exp(a_true + b_true * log_v)
        scale_pair = np.tile(np.array([0.5, 1.5], dtype=np.float64), len(base_log_v))
        signs = np.where(np.arange(len(log_v)) % 2 == 0, 1.0, -1.0)
        mu = np.zeros_like(var)
        y = mu + signs * np.sqrt(scale_pair * v_true)
        err_sq = (y - mu) ** 2

        cal = fit_log_variance_calibrator(mu, var, y)
        assert isinstance(cal, LogVarianceCalibrator), label
        assert bool(getattr(cal, "success", True)), label

        assert cal.intercept == pytest.approx(a_true, abs=1e-4), label
        assert cal.slope == pytest.approx(b_true, abs=1e-4), label

        def _exact_nll(
            a: float, b: float, *, _lv: np.ndarray = log_v, _e2: np.ndarray = err_sq
        ) -> float:
            eta = a + b * _lv
            return 0.5 * float(np.mean(eta + _e2 * np.exp(-eta)))

        a_hat, b_hat = cal.intercept, cal.slope
        h = 1e-5
        fd_grad_a = (_exact_nll(a_hat + h, b_hat) - _exact_nll(a_hat - h, b_hat)) / (2.0 * h)
        fd_grad_b = (_exact_nll(a_hat, b_hat + h) - _exact_nll(a_hat, b_hat - h)) / (2.0 * h)
        assert abs(fd_grad_a) < 1e-5, f"{label}: fd_grad_a={fd_grad_a}"
        assert abs(fd_grad_b) < 1e-5, f"{label}: fd_grad_b={fd_grad_b}"

        opt_loss = _exact_nll(a_hat, b_hat)
        for da in (-1e-3, 0.0, 1e-3):
            for db in (-1e-3, 0.0, 1e-3):
                assert opt_loss <= _exact_nll(a_hat + da, b_hat + db) + 1e-12, label

        cal_var = apply_log_variance_calibrator(var, cal)
        np.testing.assert_allclose(cal_var, v_true, rtol=1e-3, atol=0.0)
