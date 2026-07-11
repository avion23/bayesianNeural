import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import src.models as models_module
from src.models import BNN
from src.probabilistic import student_t_nll
from src.training.core import evaluate_model


def _model():
    torch.manual_seed(19)
    return BNN(window_size=3, bnn_sizes=[5, 2], num_features=2,
               horizon_steps=4, student_t_df=4.5)


def test_interval_free_prediction_preserves_every_common_value_exactly():
    model = _model()
    x = torch.randn(7, 3, 2)
    full = model.predict_with_pfp(x)
    fast = model.predict_with_pfp(x, include_intervals=False)

    assert "pred_interval_95" in full and "pred_interval_80" in full
    assert "pred_interval_95" not in fast and "pred_interval_80" not in fast
    assert fast.keys() == full.keys() - {"pred_interval_95", "pred_interval_80"}
    for key in fast:
        torch.testing.assert_close(fast[key], full[key], rtol=0, atol=0)


def test_validation_fast_path_preserves_metrics_and_does_not_compute_quantiles(monkeypatch):
    model = _model()
    x = torch.randn(12, 3, 2)
    y = torch.randn(12)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    original_predict = model.predict_with_pfp

    def full_prediction(batch, *, include_intervals=True):
        return original_predict(batch, include_intervals=True)

    monkeypatch.setattr(model, "predict_with_pfp", full_prediction)
    reference = evaluate_model(model, loader, "cpu", config={"threshold_sweep": [0.0]})

    monkeypatch.setattr(model, "predict_with_pfp", original_predict)

    def forbidden_quantile(*args, **kwargs):
        raise AssertionError("validation computed an unused predictive interval")

    monkeypatch.setattr(models_module, "student_t_quantile", forbidden_quantile)
    actual = evaluate_model(model, loader, "cpu", config={"threshold_sweep": [0.0]})
    assert actual.keys() == reference.keys()
    for key, expected in reference.items():
        if isinstance(expected, float):
            assert actual[key] == pytest.approx(expected, rel=0, abs=0)
        else:
            assert actual[key] == expected


def test_training_gradients_are_unchanged_by_prediction_fast_path():
    model_a = _model()
    model_b = copy.deepcopy(model_a)
    x = torch.randn(9, 3, 2)
    target = torch.randn(9)

    model_b.predict_with_pfp(x, include_intervals=False)
    for model in (model_a, model_b):
        output = model.forward_pfp_train(x)
        loss = student_t_nll(
            output["location"].squeeze(-1),
            output["student_t_scale"].squeeze(-1),
            output["student_t_df"],
            target,
        )
        loss.backward()

    for (name_a, parameter_a), (name_b, parameter_b) in zip(
        model_a.named_parameters(), model_b.named_parameters()
    ):
        assert name_a == name_b
        assert parameter_a.grad is not None and parameter_b.grad is not None
        torch.testing.assert_close(parameter_a.grad, parameter_b.grad, rtol=0, atol=0)
