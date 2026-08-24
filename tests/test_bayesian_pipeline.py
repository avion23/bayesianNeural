import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.bayesian_last_layer import MODEL_SCHEMA_VERSION, MODEL_TYPE
from src.inference import _validate_checkpoint_schema
from src.model_builder import build_model
from src.training.config import (
    PRESETS,
    get_default_config,
    get_preset_config,
    validate_config,
)
from src.training.core import (
    evaluate_model,
    predictive_selection_score,
    run_training,
)
from src.utils import beta_schedule
from cli import build_parser, parse_asset_files


def _small_config():
    config = get_default_config()
    config.update(
        {
            "window_size": 3,
            "num_features": 2,
            "hidden_size": 8,
            "batch_size": 5,
            "epochs": 3,
            "min_epochs": 1,
            "patience": 3,
            "beta_warmup_epochs": 1,
            "eval_interval": 1,
            "target_mode": "forward_return",
            "horizon": 1,
            "gamma": 1.0,
            "activation": "silu",
            "threshold_sweep": [],
        }
    )
    return validate_config(config)


def test_every_advertised_preset_is_runnable():
    for name in PRESETS:
        config = get_preset_config(name)
        assert config["model_type"] == MODEL_TYPE
        assert config["model_schema_version"] == MODEL_SCHEMA_VERSION


def test_variational_model_rejects_tempered_kl_and_moving_prior():
    config = get_default_config()
    config["max_beta"] = 0.01
    try:
        validate_config(config)
    except ValueError as error:
        assert "tempered Bayes" in str(error)
    else:
        raise AssertionError("tempered objective was accepted")

    config = get_default_config()
    config["eb_enabled"] = True
    try:
        validate_config(config)
    except ValueError as error:
        assert "prior" in str(error)
    else:
        raise AssertionError("moving prior was accepted")

    config = get_default_config()
    config["beta_schedule"] = "cyclical"
    with pytest.raises(ValueError, match="final coefficient"):
        validate_config(config)


def test_beta_warmup_is_monotone_and_reaches_one():
    for schedule in ("linear", "cosine", "exponential"):
        values = [beta_schedule(epoch, 4, schedule) for epoch in range(1, 7)]
        assert values == sorted(values)
        assert values[3:] == [1.0, 1.0, 1.0]


def test_schema_and_feature_width_fail_closed():
    with pytest.raises(ValueError, match="model_schema_version=4"):
        _validate_checkpoint_schema(
            {"model_type": MODEL_TYPE, "model_schema_version": 3}
        )

    config = get_default_config()
    config["hidden_size"] = 2
    with pytest.raises(ValueError, match="at least 4"):
        validate_config(config)


def test_supported_cli_has_no_legacy_optimizer(tmp_path):
    asset = tmp_path / "asset.parquet"
    asset.write_bytes(b"parquet-placeholder")
    assert parse_asset_files(str(asset)) == [str(asset)]
    with pytest.raises(ValueError, match="Parquet only"):
        csv = tmp_path / "asset.csv"
        csv.write_text("x")
        parse_asset_files(str(csv))
    with pytest.raises(SystemExit):
        build_parser().parse_args(["optimize"])


def test_model_builder_has_one_bayesian_head():
    model = build_model(_small_config())
    assert model.model_type == MODEL_TYPE
    assert not hasattr(model, "bnn_layers")
    assert model.location_head.mean.shape == (8 // 2 + 1,)


def test_threshold_sweep_is_diagnostic_not_a_selected_policy():
    torch.manual_seed(3)
    config = _small_config()
    config["trade_threshold"] = 1e6
    config["threshold_sweep"] = [0.0, 1e6]
    model = build_model(config)
    x = torch.randn(13, 3, 2)
    y = torch.randn(13)
    metrics = evaluate_model(
        model,
        DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False),
        "cpu",
        config=config,
    )
    assert metrics["strategy_threshold"] == 1e6
    assert metrics["trade_coverage"] == 0.0
    assert len(metrics["threshold_sweep"]) == 2
    assert metrics["diagnostic_best_threshold"] in {0.0, 1e6}
    assert predictive_selection_score(metrics) == -metrics["val_loss"]


def test_small_training_run_is_end_to_end_and_side_effect_free(tmp_path, monkeypatch):
    torch.manual_seed(7)
    monkeypatch.chdir(tmp_path)
    config = _small_config()
    train = (torch.randn(20, 3, 2), torch.randn(20))
    validation = (torch.randn(11, 3, 2), torch.randn(11))
    result = run_training(
        config,
        device="cpu",
        preloaded_data=(train, validation, {}),
    )
    repeated = run_training(
        config,
        device="cpu",
        preloaded_data=(train, validation, {}),
    )

    for key, value in result["model"].state_dict().items():
        torch.testing.assert_close(
            value, repeated["model"].state_dict()[key], rtol=0, atol=0
        )
    assert result["config"]["num_features"] == 2
    assert result["config"]["model_schema_version"] == MODEL_SCHEMA_VERSION
    assert result["final_metrics"]["n_samples"] == 11
    assert (
        result["final_metrics"]["selection_score"]
        == -result["final_metrics"]["val_loss"]
    )
    assert "selection_score" in result["history"]
    assert list(tmp_path.iterdir()) == []
