"""Atomic, tensor-only training progress state.

Progress files are deliberately separate from the public checkpoint.  The
public checkpoint remains a strict schema while this file is allowed to carry
optimizer state and an unfinished training boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RunConfig
from .data import FEATURE_NAMES, PreparedData, ExampleSplit

PROGRESS_FORMAT_VERSION = 1
STATE_FILENAME = "progress_state.pt"
MANIFEST_FILENAME = "progress.json"
HISTORY_FILENAME = "history.json"
_STATE_FILENAMES = (STATE_FILENAME, "progress_state.1.pt")

_STATE_KEYS = {
    "progress_format_version",
    "identity",
    "phase",
    "epoch",
    "last_completed_phase",
    "last_completed_epoch",
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "best_state",
    "best_metric",
    "best_epoch",
    "stale_count",
    "history",
    "rng_state",
    "context",
}


class ProgressError(ValueError):
    """Raised when progress is missing, corrupt, or belongs to another run."""


def _primitive(value: Any) -> Any:
    """Convert numpy scalar containers to values accepted by weights_only load."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_primitive(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _primitive(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_primitive(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_primitive(item) for item in value)
    return value


def _validate_tree(value: Any, path: str = "state") -> None:
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ProgressError(f"{path} contains a non-strided tensor")
        if value.is_floating_point() or value.is_complex():
            if not bool(torch.isfinite(value).all()):
                raise ProgressError(f"{path} contains non-finite tensor values")
        return
    if value is None or isinstance(value, (str, bool, int, float)):
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_tree(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, (str, int)):
                raise ProgressError(f"{path} has an unsupported key")
            _validate_tree(item, f"{path}.{key}")
        return
    raise ProgressError(f"{path} contains unsupported value {type(value).__name__}")


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ProgressError("run identity is not JSON serializable") from error


def identity_digest(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()


def canonical_config_identity(config: RunConfig) -> dict[str, Any]:
    """Return the exact validated config representation used for identity."""
    return json.loads(_canonical(config.to_dict()))


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_array(digest: Any, value: np.ndarray) -> None:
    array = np.ascontiguousarray(value)
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(repr(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))


def _split_identity(split: ExampleSplit) -> dict[str, Any]:
    if len(split) == 0:
        raise ValueError("prepared split cannot be empty")
    return {
        "count": len(split),
        "first_start_bar": int(split.start_bar[0]),
        "first_end_bar": int(split.end_bar[0]),
        "first_target_end_bar": int(split.target_end_bar[0]),
        "first_end_time_ns": int(split.end_time_ns[0]),
        "last_start_bar": int(split.start_bar[-1]),
        "last_end_bar": int(split.end_bar[-1]),
        "last_target_end_bar": int(split.target_end_bar[-1]),
        "last_end_time_ns": int(split.end_time_ns[-1]),
    }


def prepared_data_fingerprint(data: PreparedData) -> str:
    digest = hashlib.sha256()
    digest.update(str(int(data.expected_interval_ns)).encode("ascii"))
    for name, split in (
        ("train", data.train),
        ("validation", data.validation),
        ("test", data.test),
    ):
        digest.update(name.encode("ascii"))
        for field in (
            "inputs",
            "targets",
            "start_bar",
            "end_bar",
            "target_end_bar",
            "end_time_ns",
            "transition_steps",
        ):
            _hash_array(digest, getattr(split, field))
    _hash_array(digest, data.normalizer.feature_center)
    _hash_array(digest, data.normalizer.feature_scale)
    digest.update(repr(float(data.normalizer.target_scale)).encode("ascii"))
    return digest.hexdigest()


def _source_identity(cwd: str | Path | None = None) -> dict[str, str] | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return {"git_commit": commit} if commit else None


def source_identity(cwd: str | Path | None = None) -> dict[str, str] | None:
    """Return stable source identity; deliberately omit dirty-file hashes."""
    return _source_identity(cwd)


def build_run_identity(
    config: RunConfig,
    data: PreparedData,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
    raw_data_sha256: str | None = None,
    source_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed identity without embedding prepared arrays."""
    source = (
        dict(source_identity)
        if source_identity is not None
        else _source_identity()
    )
    data_identity: dict[str, Any] = {
        "raw_data_sha256": raw_data_sha256,
        "prepared_data_sha256": prepared_data_fingerprint(data),
        "exchange": exchange,
        "symbol": symbol,
        "feature_names": list(FEATURE_NAMES),
        "interval_ns": int(data.expected_interval_ns),
        "split_counts": {
            "train": len(data.train),
            "validation": len(data.validation),
            "test": len(data.test),
        },
        "split_boundaries": {
            "train": _split_identity(data.train),
            "validation": _split_identity(data.validation),
            "test": _split_identity(data.test),
        },
    }
    config_identity = canonical_config_identity(config)
    return {
        "config_identity": config_identity,
        "config_sha256": identity_digest(config_identity),
        "data_identity": data_identity,
        "source_identity": source,
    }


def _identity_compatible(actual: Any, expected: Any) -> bool:
    """Allow a pending manifest to contain only the known raw-input fields."""
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return all(
            key in expected and _identity_compatible(value, expected[key])
            for key, value in actual.items()
        )
    return actual == expected


def capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            "state": [int(value) for value in numpy_state[1]],
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state().clone(),
        "cuda": [value.clone() for value in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore_rng_state(value: Mapping[str, Any]) -> None:
    try:
        random.setstate(tuple(value["python"]))
        numpy_value = value["numpy"]
        np.random.set_state(
            (
                str(numpy_value["bit_generator"]),
                np.asarray(numpy_value["state"], dtype=np.uint32),
                int(numpy_value["pos"]),
                int(numpy_value["has_gauss"]),
                float(numpy_value["cached_gaussian"]),
            )
        )
        torch.set_rng_state(value["torch"].cpu())
        if value.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(value["cuda"])
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ProgressError("progress RNG state is invalid") from error


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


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


class ProgressStore:
    """Own one output directory's atomic intermediate state."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.state_path = self.root / STATE_FILENAME
        self.manifest_path = self.root / MANIFEST_FILENAME
        self.history_path = self.root / HISTORY_FILENAME
        self._pending_created = False

    def read_manifest(self) -> dict[str, Any]:
        try:
            with self.manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
        except FileNotFoundError as error:
            raise ProgressError("progress manifest does not exist") from error
        except (OSError, json.JSONDecodeError) as error:
            raise ProgressError("progress manifest is unreadable") from error
        if not isinstance(manifest, dict):
            raise ProgressError("progress manifest must be an object")
        self._manifest_state_path(manifest)
        return manifest

    def initialize_pending(self, identity: Mapping[str, Any]) -> None:
        if self.manifest_path.exists() or any(
            path.exists() or path.is_symlink() for path in self._state_paths()
        ):
            raise ProgressError(
                f"output already has progress; use --resume: {self.manifest_path}"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        state = self._empty_state(identity, phase="prepare")
        self.save_state(
            state,
            status="pending",
            elapsed_seconds=0.0,
            last_step_seconds=0.0,
            examples_per_second=0.0,
        )
        self._pending_created = True

    initialize = initialize_pending

    def prepare(
        self,
        identity: Mapping[str, Any],
        *,
        resume: bool,
    ) -> dict[str, Any] | None:
        """Validate/open a run; return its last state when resuming."""
        if not self.manifest_path.exists():
            self.initialize_pending(identity)
            return None
        manifest = self.read_manifest()
        status = manifest.get("status")
        if status not in {"pending", "running", "complete"}:
            raise ProgressError("progress manifest status is invalid")
        if status == "complete":
            raise ProgressError("progress is already complete")
        actual_identity = manifest.get("identity")
        if not isinstance(actual_identity, Mapping) or not _identity_compatible(
            actual_identity, identity
        ):
            raise ProgressError("progress identity does not match this run")
        if not resume and not self._pending_created:
            raise ProgressError(
                f"incomplete progress exists; rerun with --resume: {self.manifest_path}"
            )
        state = self.load_state(identity, allow_partial=status == "pending")
        if resume:
            return state
        self._pending_created = False
        return None

    def load_state(
        self,
        expected_identity: Mapping[str, Any] | None = None,
        *,
        allow_partial: bool = False,
    ) -> dict[str, Any]:
        manifest = self.read_manifest()
        if manifest.get("progress_format_version") != PROGRESS_FORMAT_VERSION:
            raise ProgressError("unsupported progress manifest version")
        if manifest.get("status") not in {"pending", "running", "complete"}:
            raise ProgressError("progress manifest status is invalid")
        manifest_identity = manifest.get("identity")
        if not isinstance(manifest_identity, Mapping):
            raise ProgressError("progress manifest identity is invalid")
        if manifest.get("identity_sha256") != identity_digest(manifest_identity):
            raise ProgressError("progress manifest identity digest is invalid")
        state_path = self._manifest_state_path(manifest)
        try:
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
            raise ProgressError("progress binary state is unreadable") from error
        self._validate_state(payload)
        state_identity = payload["identity"]
        if allow_partial:
            compatible = _identity_compatible(manifest_identity, state_identity) and _identity_compatible(
                state_identity, expected_identity
            )
        else:
            compatible = (
                _canonical(manifest_identity) == _canonical(state_identity)
                and (
                    expected_identity is None
                    or _canonical(state_identity) == _canonical(expected_identity)
                )
            )
        if not compatible:
            raise ProgressError("progress identity does not match this run")
        return payload

    load = load_state

    def save_state(
        self,
        state: Mapping[str, Any],
        *,
        status: str = "running",
        elapsed_seconds: float = 0.0,
        last_step_seconds: float = 0.0,
        examples_per_second: float = 0.0,
    ) -> None:
        payload = dict(state)
        self._validate_state(payload)
        if status not in {"pending", "running"}:
            raise ProgressError("state status must be pending or running")
        identity = payload["identity"]
        state_path = self._next_state_path()
        _atomic_torch(state_path, payload)
        _atomic_json(
            self.history_path,
            payload["history"],
        )
        manifest = {
            "progress_format_version": PROGRESS_FORMAT_VERSION,
            "status": status,
            "phase": payload["phase"],
            "epoch": int(payload["epoch"]),
            "elapsed_seconds": float(elapsed_seconds),
            "last_step_seconds": float(last_step_seconds),
            "epoch_duration_seconds": float(last_step_seconds),
            "examples_per_second": float(examples_per_second),
            "state_path": state_path.name,
            "history_path": self.history_path.name,
            "identity": identity,
            "identity_sha256": identity_digest(identity),
        }
        _atomic_json(self.manifest_path, manifest)
        self.state_path = state_path

    # The shorter name is useful to callers that treat each boundary as a commit.
    commit = save_state
    save = save_state

    def mark_complete(
        self,
        *,
        summary: Mapping[str, Any] | None = None,
        elapsed_seconds: float | None = None,
        last_step_seconds: float | None = None,
        examples_per_second: float | None = None,
    ) -> None:
        manifest = self.read_manifest()
        if manifest.get("status") == "complete":
            return
        state = self.load_state()
        manifest["status"] = "complete"
        manifest["phase"] = state["phase"]
        manifest["epoch"] = int(state["epoch"])
        if elapsed_seconds is not None:
            manifest["elapsed_seconds"] = float(elapsed_seconds)
        if last_step_seconds is not None:
            manifest["last_step_seconds"] = float(last_step_seconds)
        if examples_per_second is not None:
            manifest["examples_per_second"] = float(examples_per_second)
        if summary is not None:
            _validate_tree(dict(summary), "summary")
            manifest["summary"] = dict(summary)
        _atomic_json(self.manifest_path, manifest)

    def _state_paths(self) -> tuple[Path, ...]:
        return tuple(self.root / name for name in _STATE_FILENAMES)

    def _manifest_state_path(self, manifest: Mapping[str, Any]) -> Path:
        state_name = manifest.get("state_path", STATE_FILENAME)
        if not isinstance(state_name, str) or state_name not in _STATE_FILENAMES:
            raise ProgressError(
                "progress state path is not an allowed generation or is outside the output directory"
            )
        state_path = self.root / state_name
        try:
            resolved_root = self.root.resolve()
            resolved_state = state_path.resolve()
        except (OSError, RuntimeError) as error:
            raise ProgressError("progress state path is invalid") from error
        if resolved_state.parent != resolved_root or resolved_state.name != state_name:
            raise ProgressError("progress state path is outside the output directory")
        self.state_path = state_path
        return state_path

    def _next_state_path(self) -> Path:
        if not self.manifest_path.exists():
            return self.root / _STATE_FILENAMES[0]
        current = self._manifest_state_path(self.read_manifest())
        next_name = (
            _STATE_FILENAMES[1]
            if current.name == _STATE_FILENAMES[0]
            else _STATE_FILENAMES[0]
        )
        return self.root / next_name

    @staticmethod
    def _empty_state(identity: Mapping[str, Any], *, phase: str) -> dict[str, Any]:
        return {
            "progress_format_version": PROGRESS_FORMAT_VERSION,
            "identity": dict(identity),
            "phase": phase,
            "epoch": 0,
            "last_completed_phase": phase,
            "last_completed_epoch": 0,
            "model_state_dict": {},
            "optimizer_state_dict": None,
            "scheduler_state_dict": None,
            "best_state": None,
            "best_metric": None,
            "best_epoch": 0,
            "stale_count": 0,
            "history": [],
            "rng_state": capture_rng_state(),
            "context": {},
        }

    @staticmethod
    def _validate_state(value: Any) -> None:
        if not isinstance(value, Mapping) or set(value) != _STATE_KEYS:
            raise ProgressError("progress state keys are invalid")
        if value["progress_format_version"] != PROGRESS_FORMAT_VERSION:
            raise ProgressError("unsupported progress format version")
        if not isinstance(value["identity"], Mapping):
            raise ProgressError("progress identity is invalid")
        if not isinstance(value["phase"], str) or not value["phase"]:
            raise ProgressError("progress phase is invalid")
        if not isinstance(value["epoch"], int) or value["epoch"] < 0:
            raise ProgressError("progress epoch is invalid")
        if value["last_completed_phase"] != value["phase"]:
            raise ProgressError("progress completed phase is inconsistent")
        if value["last_completed_epoch"] != value["epoch"]:
            raise ProgressError("progress completed epoch is inconsistent")
        if not isinstance(value["model_state_dict"], Mapping):
            raise ProgressError("progress model state is invalid")
        if value["best_state"] is not None and not isinstance(
            value["best_state"], Mapping
        ):
            raise ProgressError("progress best state is invalid")
        if not isinstance(value["history"], list):
            raise ProgressError("progress history is invalid")
        if not isinstance(value["context"], Mapping):
            raise ProgressError("progress context is invalid")
        _validate_tree(value)


def clone_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone model tensors to CPU so progress is portable across devices."""
    result: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ProgressError("model state dictionaries must contain tensors")
        result[name] = value.detach().cpu().clone()
    return result


def cpu_tree(value: Any) -> Any:
    """Move optimizer tensors to CPU while retaining primitive containers."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return _primitive(value)


__all__ = [
    "HISTORY_FILENAME",
    "MANIFEST_FILENAME",
    "PROGRESS_FORMAT_VERSION",
    "ProgressError",
    "ProgressStore",
    "STATE_FILENAME",
    "build_run_identity",
    "canonical_config_identity",
    "capture_rng_state",
    "clone_state_dict",
    "cpu_tree",
    "identity_digest",
    "prepared_data_fingerprint",
    "restore_rng_state",
    "sha256_file",
    "source_identity",
]
