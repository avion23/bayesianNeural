"""Phase-8 replica guard: ``train_fixed_variance`` mirrors the package loop.

``scripts/phase8_multiscale.py`` hand-copies the training loop ("Mirrors
``train_model`` exactly -- only the loss changes") for the H2 mean-only
ablation, with no equality guard.  If ``bayesian_neural.training`` changes,
the replica drifts silently and the published phase-8 diagnostic numbers
become unreproducible.  This test pins the replica to the package loop
mechanics: seeding, tensor construction, model build, optimizer, batching,
loss wiring, KL scaling, gradient clip, per-epoch validation selection,
early stopping, and best-state restore must all stay bit-identical.

Mechanics of the guard (no script edits)
----------------------------------------
The replica is hardwired to the fixed-variance loss
``gaussian_nll(output.mean, fixed, batch_target)``, but ``gaussian_nll`` and
``build_model`` are module-level names of the script's own namespace.  The
test reroutes those two seams at test time: ``build_model`` returns the real
package model with instance-level ``forward``/``predict`` wrappers that
capture ``output.total_variance``, and the script-level ``gaussian_nll``
computes the package's heteroskedastic loss
``gaussian_nll(mean, output.total_variance, target)`` from the captured
tensors.  The replica then runs the exact package loss on its (otherwise
unmodified) copy of the package loop, so one ``train_fixed_variance`` call
must reproduce one ``train_model`` call bitwise:

* identical per-epoch ``train_nll`` / ``validation_nll`` history values,
* identical best-epoch selection and early stopping,
* identical final state dict (``torch.equal`` on every tensor, including
  ``weight_mu`` / ``bias_mu`` and the rho parameters).

Any loop-mechanics change inside ``bayesian_neural.training`` that the
replica does not mirror breaks the bitwise equality below.  (Additive
history fields that only ``train_model`` records are ignored: the replica
predates them and cannot carry them.)

The fixture follows ``tests/test_selection_tail.py``: a tiny synthetic
``MarketSeries`` prepared with a small config (window 8, horizon 4,
~24/3/3 examples under the stride discipline, hidden (8, 6), batch 2 --
partial batches and multi-batch validation passes included).  The two
phase-8 regimes (winner/clipfix) exercise both gradient-clip branches.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

phase8 = importlib.import_module("scripts.phase8_multiscale")

# Imports follow repository-path setup above (E402).
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import MarketSeries, prepare_data  # noqa: E402
from bayesian_neural.probability import gaussian_nll as package_gaussian_nll  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

# Phase-8 REGIMES (winner keeps the repo-default learning rate).
REGIMES = (
    ("winner", {"gradient_clip": 1.0}),
    ("clipfix", {"gradient_clip": 150.0, "learning_rate": 1e-2}),
)


def _market(count: int = 150, seed: int = 0) -> MarketSeries:
    """Synthetic OHLCV whose per-bar volatility ramps toward the present."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 1.0, count)
    scale = 1.0 + 4.0 * np.arange(count) / count
    close = 100.0 * np.exp(np.cumsum(0.0008 * scale * steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + 0.0008 * scale)
    low = np.minimum(open_, close) * (1.0 - 0.0008 * scale)
    volume = 1000.0 + 100.0 * np.sin(np.arange(count) / 9.0) ** 2
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def _config(seed: int, overrides: dict[str, Any]) -> RunConfig:
    return RunConfig(
        target_mode="delayed_return",
        window_size=8,
        horizon=4,
        train_stride=4,
        hidden_sizes=(8, 6),
        batch_size=2,
        epochs=8,
        patience=3,
        min_epochs=2,
        kl_weight=0.1,
        kl_warmup_epochs=0,
        num_threads=1,
        seed=seed,
        device="cpu",
        **overrides,
    )


class _HeteroskedasticRouting:
    """Turn the replica's fixed-variance loss into the package loss.

    The script's call sites are ``gaussian_nll(output.mean, fixed, target)``
    (training batch) and ``gaussian_nll(torch.cat(locations), fixed,
    validation_target)`` (per-epoch selection).  The variance head's value
    never reaches those call sites, so ``build_model`` is also rerouted to
    wrap the model instance and capture ``output.total_variance`` at every
    forward/predict.  The captured tensors are exactly the ones the package
    loss would receive, in the exact order.  As a side product (used for the
    history assertion) the routing records the same floats the replica loop
    feeds into its history rows: per-batch NLL values with the batch weight
    ``(end - start) / total``, and the per-epoch selection NLL.
    """

    def __init__(self, total_train_examples: int) -> None:
        self.total_train_examples = total_train_examples
        self.mode: str | None = None
        self.batch_variance: torch.Tensor | None = None
        self.predict_variances: list[torch.Tensor] = []
        self.batch_nll_calls = 0
        self.predict_nll_calls = 0
        self.epoch_train_nll = 0.0
        self.history: list[dict[str, float]] = []

    def wrap_forward(self, original_forward):
        def wrapped(inputs):
            output = original_forward(inputs)
            self.mode = "batch"
            self.batch_variance = output.total_variance
            return output

        return wrapped

    def wrap_predict(self, original_predict):
        def wrapped(inputs):
            output = original_predict(inputs)
            self.predict_variances.append(output.total_variance.cpu())
            self.mode = "predict"
            return output

        return wrapped

    def gaussian_nll(self, mean, variance, target):
        # Both script call sites pass the scalar `fixed` tensor as the
        # variance; the mode flag disambiguates the two routing branches.
        if self.mode == "batch":
            assert variance.ndim == 0
            self.batch_nll_calls += 1
            value = package_gaussian_nll(mean, self.batch_variance, target)
            weight = len(target) / self.total_train_examples
            self.epoch_train_nll += weight * float(value.detach())
            return value
        assert self.mode == "predict", f"unexpected routing mode {self.mode!r}"
        self.predict_nll_calls += 1
        stacked = torch.cat(self.predict_variances)
        self.predict_variances.clear()
        # The package's selection metric (predictive_nll) runs on
        # PredictionArrays, whose __post_init__ widens every array to
        # float64; widen identically so the reduction is bit-identical.
        value = package_gaussian_nll(mean.double(), stacked.double(), target.double())
        self.history.append(
            {
                "train_nll": self.epoch_train_nll,
                "validation_nll": float(value.detach()),
            }
        )
        self.epoch_train_nll = 0.0
        return value


def _run_replica(monkeypatch, config: RunConfig, data):
    """Run ``phase8.train_fixed_variance`` with the package loss routed in.

    Returns (result, captured model, routing).  Only the script's own module
    namespace is patched; ``bayesian_neural.training`` is untouched.
    """
    routing = _HeteroskedasticRouting(total_train_examples=len(data.train))
    original_build_model = phase8.build_model
    built: dict[str, torch.nn.Module] = {}

    def build_and_wire(config: RunConfig):
        model = original_build_model(config)
        model.forward = routing.wrap_forward(model.forward)
        model.predict = routing.wrap_predict(model.predict)
        built["model"] = model
        return model

    monkeypatch.setattr(phase8, "build_model", build_and_wire)
    monkeypatch.setattr(phase8, "gaussian_nll", routing.gaussian_nll)
    result = phase8.train_fixed_variance(config, data)
    # The guard is void if the patched seams were not exercised.
    assert routing.batch_nll_calls > 0
    assert routing.predict_nll_calls > 0
    return result, built["model"], routing


@pytest.mark.parametrize(("regime", "overrides"), REGIMES)
@pytest.mark.parametrize("seed", (0, 3))
def test_train_fixed_variance_replica_matches_train_model_bitwise(
    monkeypatch, seed: int, regime: str, overrides: dict[str, Any]
):
    config = _config(seed, overrides)
    data = prepare_data(_market(seed=seed), config)
    assert len(data.train) >= 16
    assert len(data.validation) >= 2
    assert len(data.test) >= 2

    reference = train_model(config, data)
    replica, replica_model, routing = _run_replica(monkeypatch, config, data)

    # History: identical length and bitwise-identical shared values.
    assert len(routing.history) == len(reference.history) >= 2
    for epoch, (row, expected) in enumerate(
        zip(routing.history, reference.history), start=1
    ):
        assert row["train_nll"] == expected["train_nll"], (
            f"{regime} seed {seed}: train_nll diverged at epoch {epoch}"
        )
        assert row["validation_nll"] == expected["validation_nll"], (
            f"{regime} seed {seed}: validation_nll diverged at epoch {epoch}"
        )
        assert expected["epoch"] == float(epoch)

    # Best-epoch selection and early stopping took identical decisions.
    assert replica["best_epoch"] == reference.best_epoch
    # The package's running-minimum selection (strict <) lands on the first
    # epoch achieving the minimal recorded validation NLL.
    argmin_epoch = 1 + min(
        range(len(reference.history)),
        key=lambda index: (reference.history[index]["validation_nll"], index),
    )
    assert reference.best_epoch == argmin_epoch
    # The replica's own bookkeeping (its last accumulated train_nll) agrees
    # with the routed package-loss trajectory and with train_model's.
    assert replica["final_train_nll"] == routing.history[-1]["train_nll"]
    assert replica["final_train_nll"] == reference.history[-1]["train_nll"]

    # Final weights: bitwise equal state dict -- weight_mu/bias_mu (the
    # trained mean path) and weight_rho/bias_rho (trained through the
    # variance term of the heteroskedastic loss) alike.
    reference_state = reference.model.state_dict()
    replica_state = replica_model.state_dict()
    assert set(reference_state) == set(replica_state)
    for key in ("bnn_layers.0.weight_mu", "bnn_layers.0.bias_mu"):
        assert key in reference_state
    for key, expected in reference_state.items():
        assert torch.equal(replica_state[key], expected), (
            f"{regime} seed {seed}: state tensor {key!r} diverged from "
            "bayesian_neural.training.train_model; the phase-8 replica is "
            "no longer a faithful copy of the package training loop"
        )
    # Non-vacuity: training actually moved the objective across epochs, so
    # the bitwise equality pins a real shared trajectory, not a constant.
    assert reference.best_epoch >= 1
    assert reference.history[-1]["train_nll"] != reference.history[0]["train_nll"]
