"""Eternal law: OOD shock distance grows epistemic and total variance monotonically."""

from __future__ import annotations

import itertools

import pytest
import torch

from bayesian_neural.core import BayesianReturnModel

_MULTIPLIERS: tuple[float, ...] = (0.0, 2.0, 5.0, 15.0)


@pytest.mark.parametrize("seed", [7, 17])
@pytest.mark.parametrize("with_input_variance", [False, True])
def test_ood_multiplier_sweep_grows_epistemic_and_total_variance(
    seed: int,
    with_input_variance: bool,
) -> None:
    """Sweeping k in [0, 2, 5, 15] on window/static inputs grows epistemic and total variance."""
    torch.manual_seed(seed)
    win_size, n_dyn, n_static = 6, 6, 4
    train_win = torch.randn(128, win_size, n_dyn) * 0.5
    train_static = torch.randn(128, n_static) * 0.5

    model = BayesianReturnModel(
        window_size=win_size,
        num_features=n_dyn,
        num_static_features=n_static,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
        stein_alpha=0.10,
        input_leak=0.05,
        rho_init=-3.5,
    )
    model.fit_summary_whitening(train_win, train_static)
    model.eval()

    anchor_win = train_win[0:1]
    anchor_static = train_static[0:1]
    dir_win = torch.ones_like(anchor_win)
    dir_static = torch.ones_like(anchor_static)

    win_var = torch.full_like(anchor_win, 0.25) if with_input_variance else None
    static_var = torch.full_like(anchor_static, 0.25) if with_input_variance else None

    epis: list[float] = []
    totals: list[float] = []
    for k in _MULTIPLIERS:
        out = model.predict(
            anchor_win + k * dir_win,
            anchor_static + k * dir_static,
            input_variance=win_var,
            static_variance=static_var,
        )
        epis.append(float(out.epistemic_variance.item()))
        totals.append(float(out.total_variance.item()))

    for prev, curr in itertools.pairwise(epis):
        assert curr > prev, f"epistemic variance failed strict OOD growth: {epis}"
    for prev, curr in itertools.pairwise(totals):
        assert curr > prev, f"total variance failed strict OOD growth: {totals}"

    if not with_input_variance:
        # Adding positive input_variance and static_variance strictly increases epistemic uncertainty.
        for k in _MULTIPLIERS:
            det = model.predict(anchor_win + k * dir_win, anchor_static + k * dir_static)
            unc = model.predict(
                anchor_win + k * dir_win,
                anchor_static + k * dir_static,
                input_variance=torch.full_like(anchor_win, 0.25),
                static_variance=torch.full_like(anchor_static, 0.25),
            )
            assert unc.epistemic_variance > det.epistemic_variance
            assert unc.total_variance > det.total_variance


def test_trunk_ood_tail_and_input_variance_multiplier_monotonicity() -> None:
    """Trunk-only Stein slope prevents OOD collapse, and input_variance sweep grows uncertainty."""
    torch.manual_seed(29)
    win_size, n_dyn, n_static = 5, 6, 3
    train_win = torch.randn(96, win_size, n_dyn)
    train_static = torch.randn(96, n_static)

    # 1) Trunk-only (no summary_skip): Stein alpha + input_leak preserve asymptotic OOD growth.
    torch.manual_seed(17)
    trunk = BayesianReturnModel(
        window_size=win_size,
        num_features=n_dyn,
        num_static_features=n_static,
        hidden_sizes=(16, 8),
        use_summary_skip=False,
        stein_alpha=0.15,
        input_leak=0.05,
    )
    trunk.eval()
    unit_w = torch.ones(1, win_size, n_dyn)
    unit_s = torch.ones(1, n_static)
    trunk_epis = [
        float(trunk.predict(s * unit_w, s * unit_s).epistemic_variance.item())
        for s in (100.0, 250.0, 600.0, 1500.0)
    ]
    for prev, curr in itertools.pairwise(trunk_epis):
        assert curr > prev, f"trunk OOD epistemic collapse: {trunk_epis}"

    # 2) Input-variance multiplier k in [0, 2, 5, 15] widens epistemic & total variance.
    model = BayesianReturnModel(
        window_size=win_size,
        num_features=n_dyn,
        num_static_features=n_static,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    model.fit_summary_whitening(train_win, train_static)
    # Place log-variance bias in the convex regime so aleatoric expectation also grows with var.
    with torch.no_grad():
        out_layer = model.bnn_layers[-1]
        out_layer.bias_mu[1] = -2.0
    model.eval()

    win = train_win[0:2]
    static = train_static[0:2]
    unit_win_var = torch.full_like(win, 0.1)
    unit_static_var = torch.full_like(static, 0.1)

    det = model.predict(win, static)
    epis: list[torch.Tensor] = []
    totals: list[torch.Tensor] = []
    for k in _MULTIPLIERS:
        out = model.predict(
            win,
            static,
            input_variance=k * unit_win_var,
            static_variance=k * unit_static_var,
        )
        epis.append(out.epistemic_variance)
        totals.append(out.total_variance)

    assert torch.allclose(epis[0], det.epistemic_variance)
    assert torch.allclose(totals[0], det.total_variance)
    for prev_e, curr_e in itertools.pairwise(epis):
        assert torch.all(curr_e > prev_e)
    for prev_t, curr_t in itertools.pairwise(totals):
        assert torch.all(curr_t > prev_t)
