"""Schema-8 hardened checkpoints and deterministic Gaussian prediction."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ..core import BackendName, BayesianReturnModel, ModelOutput, RunConfig, normal_quantile
from ..market import (
    ExogenousSeries,
    InferenceWindow,
    MarketSeries,
    Normalizer,
    latest_window,
    static_feature_names_for_config,
    window_feature_names_for_config,
)
from .training import TrainingResult, build_model, resolve_device

if TYPE_CHECKING:
    from ..pricing.position import DecisionPolicy, PositionAssessment, PositionSpec

SCHEMA_VERSION = 8
MODEL_TYPE = "diagonal_pfp_gaussian_bnn"
_CHECKPOINT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "model_type",
        "window_feature_names",
        "static_feature_names",
        "config",
        "normalizer",
        "expected_interval_ns",
        "model_state_dict",
        "summary",
        "history",
    }
)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _resolve_static_feature_names(result: TrainingResult) -> list[str]:
    base_static = static_feature_names_for_config(result.config)
    static_center = result.data.normalizer.static_center
    actual_static = 0 if static_center is None else len(static_center)
    if actual_static < len(base_static):
        raise ValueError(
            f"normalizer static feature width {actual_static} is smaller than "
            f"config static width {len(base_static)}"
        )
    if actual_static == len(base_static):
        return base_static
    extra = getattr(result.data, "static_feature_names", None)
    if (
        isinstance(extra, Sequence)
        and not isinstance(extra, (str, bytes))
        and len(extra) == actual_static
        and all(type(item) is str and bool(item.strip()) for item in extra)
        and list(extra[: len(base_static)]) == base_static
        and len(set(extra)) == len(extra)
    ):
        return list(extra)
    raise ValueError("exogenous static feature names are missing from TrainingResult.data")


def save_checkpoint(path: str | Path, result: TrainingResult) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "window_feature_names": window_feature_names_for_config(result.config),
        "static_feature_names": _resolve_static_feature_names(result),
        "config": result.config.to_dict(),
        "normalizer": result.data.normalizer.to_dict(),
        "expected_interval_ns": int(result.data.expected_interval_ns),
        "model_state_dict": {
            key: value.detach().cpu() for key, value in result.model.state_dict().items()
        },
        "summary": result.summary(),
        "history": list(result.history),
    }
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, destination)
        _fsync_directory(destination.parent)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def load_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    """Load and validate checkpoint schema; incompatible versions fail closed."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or frozenset(payload.keys()) != _CHECKPOINT_KEYS:
        raise ValueError("checkpoint keys do not match the schema")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema {payload['schema_version']!r} is incompatible; "
            f"expected {SCHEMA_VERSION}"
        )
    if type(payload["model_type"]) is not str or payload["model_type"] != MODEL_TYPE:
        raise ValueError("checkpoint model_type is incompatible")
    config = RunConfig.from_dict(payload["config"])

    raw_win_names = payload["window_feature_names"]
    raw_static_names = payload["static_feature_names"]
    if not isinstance(raw_win_names, list) or not all(type(item) is str for item in raw_win_names):
        raise ValueError("checkpoint window_feature_names must be a list of strings")
    if not isinstance(raw_static_names, list) or not all(
        type(item) is str for item in raw_static_names
    ):
        raise ValueError("checkpoint static_feature_names must be a list of strings")
    if raw_win_names != window_feature_names_for_config(config):
        raise ValueError("checkpoint window_feature_names contract is incompatible")
    base_static = static_feature_names_for_config(config)
    if (
        len(raw_static_names) < len(base_static)
        or raw_static_names[: len(base_static)] != base_static
        or len(set(raw_static_names)) != len(raw_static_names)
        or any(not item.strip() for item in raw_static_names)
    ):
        raise ValueError("checkpoint static_feature_names contract is incompatible")

    normalizer = Normalizer.from_dict(payload["normalizer"])
    if len(normalizer.feature_center) != config.resolved_dynamic_features:
        raise ValueError("checkpoint normalizer dynamic feature width is incompatible")
    if normalizer.static_center is None:
        if len(raw_static_names) > 0:
            raise ValueError("checkpoint normalizer static feature width is incompatible")
    elif len(normalizer.static_center) != len(raw_static_names):
        raise ValueError("checkpoint normalizer static feature width is incompatible")

    interval_ns = payload["expected_interval_ns"]
    if type(interval_ns) is not int or interval_ns <= 0:
        raise ValueError("checkpoint expected_interval_ns is invalid")

    state_dict = payload["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("checkpoint state dictionary is invalid")
    for key, tensor in state_dict.items():
        if type(key) is not str or not isinstance(tensor, torch.Tensor):
            raise ValueError("checkpoint state dictionary must map strings to tensors")
        if tensor.layout != torch.strided:
            raise ValueError(f"checkpoint tensor {key} is not strided")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ValueError(f"checkpoint tensor {key} contains non-finite values")

    if not isinstance(payload["history"], list) or not isinstance(payload["summary"], dict):
        raise ValueError("checkpoint report fields are invalid")
    return payload


def _extract_concept_buffers(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None]:
    priors: dict[int, torch.Tensor] = {}
    stds: dict[int, torch.Tensor] = {}
    prefix = "bnn_layers."
    for key, tensor in state_dict.items():
        if not key.startswith(prefix):
            continue
        parts = key.split(".")
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        layer_idx = int(parts[1])
        if parts[2] == "weight_prior_mean":
            priors[layer_idx] = tensor
        elif parts[2] == "weight_prior_std_map":
            stds[layer_idx] = tensor
    return (priors or None), (stds or None)


@dataclass(slots=True)
class BayesianPredictor:
    model: BayesianReturnModel
    config: RunConfig
    normalizer: Normalizer
    expected_interval_ns: int
    device: torch.device
    native_engine: Any = None
    static_feature_names: tuple[str, ...] = ()
    exogenous_feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        base_static = tuple(static_feature_names_for_config(self.config))
        if not self.static_feature_names:
            if self.model.num_static_features != len(base_static):
                raise ValueError(
                    "static_feature_names is required when model has exogenous static features"
                )
            self.static_feature_names = base_static
        else:
            self.static_feature_names = tuple(self.static_feature_names)
            if (
                len(self.static_feature_names) != self.model.num_static_features
                or self.static_feature_names[: len(base_static)] != base_static
                or len(set(self.static_feature_names)) != len(self.static_feature_names)
                or any(not name.strip() for name in self.static_feature_names)
            ):
                raise ValueError("static_feature_names does not match config/model static schema")
        derived_exog = tuple(self.static_feature_names[len(base_static) :])
        if self.exogenous_feature_names:
            self.exogenous_feature_names = tuple(self.exogenous_feature_names)
            if self.exogenous_feature_names != derived_exog:
                raise ValueError(
                    "exogenous_feature_names does not match static_feature_names suffix"
                )
        else:
            self.exogenous_feature_names = derived_exog

    @property
    def horizon_minutes(self) -> float:
        """Forecast horizon converted to minutes from bars and expected bar interval."""
        return float(self.config.horizon * self.expected_interval_ns) / 60_000_000_000.0

    def validate_exogenous(self, exogenous: ExogenousSeries | None) -> None:
        """Verify exogenous columns match the checkpoint's ordered exogenous schema."""
        if self.exogenous_feature_names:
            if exogenous is None:
                raise ValueError(
                    "exogenous series is required for checkpoint expecting exogenous static features "
                    f"{self.exogenous_feature_names}"
                )
            actual = tuple(exogenous.feature_names)
            if actual != self.exogenous_feature_names:
                raise ValueError(
                    "exogenous feature schema mismatch: "
                    f"expected {self.exogenous_feature_names}, got {actual}"
                )
        elif exogenous is not None:
            raise ValueError("unexpected exogenous features supplied for non-exogenous checkpoint")

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str = "cpu",
        *,
        backend: BackendName = "auto",
    ) -> BayesianPredictor:
        if backend not in ("auto", "torch", "native", "mlx"):
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'auto', 'torch', or 'native'"
            )
        if backend == "mlx":
            raise ValueError("BayesianPredictor supports 'auto', 'torch', or 'native'")
        payload = load_checkpoint_payload(path)
        config = RunConfig.from_dict(payload["config"])
        normalizer = Normalizer.from_dict(payload["normalizer"])
        num_static = 0 if normalizer.static_center is None else len(normalizer.static_center)
        state_dict = dict(payload["model_state_dict"])
        concept_priors, concept_stds = _extract_concept_buffers(state_dict)
        model = build_model(
            config,
            concept_priors=concept_priors,
            concept_prior_stds=concept_stds,
            num_static_features=num_static,
        )
        model.load_state_dict(state_dict, strict=True)
        target_device = resolve_device(device)
        model.to(target_device).eval()
        model.validate()

        native_engine: Any = None
        if backend in ("auto", "native"):
            from ..core.native_backend import NativePfpEngine, is_native_available

            use_native = False
            if backend == "native":
                if target_device.type != "cpu":
                    raise ValueError("backend='native' requires CPU device")
                if not is_native_available():
                    raise RuntimeError("Native C11 backend is unavailable")
                use_native = True
            elif target_device.type == "cpu" and is_native_available():
                use_native = True
            if use_native:
                native_engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=16)

        static_feature_names = tuple(payload["static_feature_names"])
        base_static = static_feature_names_for_config(config)
        exogenous_feature_names = tuple(static_feature_names[len(base_static) :])

        return cls(
            model=model,
            config=config,
            normalizer=normalizer,
            expected_interval_ns=int(payload["expected_interval_ns"]),
            device=target_device,
            native_engine=native_engine,
            static_feature_names=static_feature_names,
            exogenous_feature_names=exogenous_feature_names,
        )

    def close(self) -> None:
        """Release any attached native C11 inference engine."""
        engine = self.native_engine
        if engine is not None:
            engine.close()
            self.native_engine = None

    def _validate_numpy_inputs(
        self,
        normalized_window: np.ndarray,
        normalized_static: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        win = (
            normalized_window
            if isinstance(normalized_window, np.ndarray)
            and normalized_window.dtype == np.float32
            and normalized_window.flags.c_contiguous
            else np.ascontiguousarray(normalized_window, dtype=np.float32)
        )
        expected_win = (
            self.config.window_size,
            self.config.resolved_dynamic_features,
        )
        if win.shape != expected_win:
            raise ValueError(f"expected normalized window {expected_win}, got {win.shape}")
        expected_static = self.model.num_static_features
        if expected_static == 0:
            if normalized_static is not None and np.asarray(normalized_static).size != 0:
                raise ValueError("unexpected non-empty normalized_static")
            return win, None
        if normalized_static is None:
            raise ValueError(f"normalized_static of length {expected_static} is required")
        static = (
            normalized_static
            if isinstance(normalized_static, np.ndarray)
            and normalized_static.dtype == np.float32
            and normalized_static.flags.c_contiguous
            else np.ascontiguousarray(normalized_static, dtype=np.float32)
        )
        if static.shape != (expected_static,):
            raise ValueError(f"expected normalized static ({expected_static},), got {static.shape}")
        return win, static

    def _tensors(
        self,
        normalized_window: np.ndarray,
        normalized_static: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        win, static = self._validate_numpy_inputs(normalized_window, normalized_static)
        win_t = torch.from_numpy(win).unsqueeze(0).to(self.device)
        if static is None:
            return win_t, None
        static_t = torch.from_numpy(static).unsqueeze(0).to(self.device)
        return win_t, static_t

    @torch.inference_mode()
    def predict_normalized(
        self,
        normalized_window: np.ndarray,
        normalized_static: np.ndarray | None = None,
    ) -> ModelOutput:
        if self.native_engine is not None:
            win, static = self._validate_numpy_inputs(normalized_window, normalized_static)
            out = self.native_engine.predict_numpy(
                win[None, ...],
                None if static is None else static[None, ...],
            )
            return ModelOutput(
                mean=torch.from_numpy(out.mean),
                aleatoric_variance=torch.from_numpy(out.aleatoric_variance),
                epistemic_variance=torch.from_numpy(out.epistemic_variance),
                total_variance=torch.from_numpy(out.total_variance),
            )
        win_t, static_t = self._tensors(normalized_window, normalized_static)
        return self.model.predict(win_t, static_t)

    @torch.inference_mode()
    def predict_market(
        self,
        market: MarketSeries,
        *,
        exogenous: ExogenousSeries | None = None,
    ) -> dict[str, float | None]:
        self.validate_exogenous(exogenous)
        window = latest_window(
            market,
            self.config,
            self.expected_interval_ns,
            exogenous=exogenous,
        )
        norm_win = self.normalizer.normalize_inputs(window.inputs)
        if self.model.num_static_features > 0:
            norm_static = self.normalizer.normalize_static(window.static_inputs)
        elif len(window.static_inputs) != 0:
            raise ValueError(f"expected 0 static features, got {len(window.static_inputs)}")
        else:
            norm_static = None
        output = self.predict_normalized(norm_win, norm_static)
        scale = self.normalizer.target_scale
        mean = float(
            self.normalizer.denormalize_targets(
                np.asarray([float(output.mean[0])], dtype=np.float64)
            )[0]
        )
        aleatoric = float(output.aleatoric_variance[0]) * scale**2
        epistemic = float(output.epistemic_variance[0]) * scale**2
        total = float(output.total_variance[0]) * scale**2
        standard_deviation = total**0.5
        q80 = normal_quantile(0.90)
        q95 = normal_quantile(0.975)

        result: dict[str, float | None] = {
            "mean": mean,
            "location": mean,
            "aleatoric_variance": aleatoric,
            "epistemic_variance": epistemic,
            "total_variance": total,
            "total_std": standard_deviation,
            "interval_80_lower": mean - q80 * standard_deviation,
            "interval_80_upper": mean + q80 * standard_deviation,
            "interval_95_lower": mean - q95 * standard_deviation,
            "interval_95_upper": mean + q95 * standard_deviation,
        }
        if self.config.target_mode == "log_realized_volatility":
            # Total-horizon return volatility sigma_H = sqrt(H * exp(log_rv))
            # and exact log-normal quantiles/moments under log_rv ~ N(mean, total).
            median_vol = math.sqrt(float(self.config.horizon)) * math.exp(0.5 * mean)
            result["predicted_volatility"] = median_vol
            result["predicted_volatility_median"] = median_vol
            result["predicted_volatility_mean"] = median_vol * math.exp(0.125 * total)
            result["predicted_volatility_rms"] = median_vol * math.exp(0.25 * total)
            result["log_sigma_std"] = 0.5 * standard_deviation
            result["probability_up"] = None
            result["probability_down"] = None
        else:
            probability_up = float(
                0.5 * (1.0 + math.erf(mean / max(standard_deviation, 1e-12) / math.sqrt(2.0)))
            )
            result["probability_up"] = probability_up
            result["probability_down"] = 1.0 - probability_up
        return result

    @torch.inference_mode()
    def predict_position(
        self,
        window_or_series: MarketSeries | InferenceWindow,
        *,
        position: PositionSpec | None = None,
        policy: DecisionPolicy | None = None,
        vol_predictor: BayesianPredictor | None = None,
        vol_window: InferenceWindow | None = None,
        exogenous: ExogenousSeries | None = None,
    ) -> PositionAssessment:
        """Assess a trading position using this return predictor and an optional vol predictor."""
        from .paired_training import predict_position_from_predictor

        if isinstance(window_or_series, MarketSeries):
            self.validate_exogenous(exogenous)
            if vol_predictor is not None and vol_window is None:
                vol_predictor.validate_exogenous(exogenous)
        elif exogenous is not None:
            raise ValueError(
                "exogenous cannot be supplied when window_or_series is an InferenceWindow"
            )

        return predict_position_from_predictor(
            self,
            vol_predictor,
            window_or_series,
            position=position,
            policy=policy,
            vol_window=vol_window,
            exogenous=exogenous,
        )


__all__ = [
    "BayesianPredictor",
    "MODEL_TYPE",
    "SCHEMA_VERSION",
    "load_checkpoint_payload",
    "save_checkpoint",
]
