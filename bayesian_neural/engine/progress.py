"""Explicit-FSM atomic progress state for the single training path."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import pickle
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from ..core import RunConfig
from ..market import (
    ExampleSplit,
    PreparedData,
    feature_names_for_config,
    static_feature_names_for_config,
    window_feature_names_for_config,
)

PROGRESS_FORMAT_VERSION = 2
MANIFEST_FILENAME = "progress.json"
_STATE_FILENAMES = ("progress_state.0.pt", "progress_state.1.pt")
STATE_FILENAME = _STATE_FILENAMES[0]

_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "progress_format_version",
        "identity",
        "phase",
        "epoch",
        "best_epoch",
        "best_metric",
        "stale_count",
        "elapsed_seconds",
        "last_step_seconds",
        "examples_per_second",
        "model_state_dict",
        "optimizer_state_dict",
        "best_state",
        "history",
    }
)


class ProgressError(ValueError):
    """Raised when progress is missing, corrupt, or belongs to another run."""


@dataclass(frozen=True, slots=True)
class Idle:
    """Initial progress FSM state before any epoch is recorded."""


@dataclass(frozen=True, slots=True)
class Running:
    """Active training state after an epoch boundary."""

    epoch: int
    best_epoch: int
    best_metric: float | None
    stale_count: int
    elapsed_seconds: float
    last_step_seconds: float
    examples_per_second: float
    history: tuple[dict[str, float | str], ...]
    slot: int


@dataclass(frozen=True, slots=True)
class Finalized:
    """Final model selected and evaluated, awaiting completion summary."""

    epoch: int
    best_epoch: int
    best_metric: float | None
    stale_count: int
    elapsed_seconds: float
    last_step_seconds: float
    examples_per_second: float
    history: tuple[dict[str, float | str], ...]
    slot: int


@dataclass(frozen=True, slots=True)
class Completed:
    """Terminal completed state with persisted summary."""

    best_epoch: int
    elapsed_seconds: float
    history: tuple[dict[str, float | str], ...]
    summary: Mapping[str, Any]
    slot: int


ProgressState = Idle | Running | Finalized | Completed


@dataclass(frozen=True, slots=True)
class StartRun:
    """Initialize a fresh training run at epoch 0."""


@dataclass(frozen=True, slots=True)
class RecordEpoch:
    """Advance one completed training epoch."""

    epoch: int
    best_epoch: int
    best_metric: float | None
    stale_count: int
    step_seconds: float
    examples: int
    history_row: Mapping[str, float | str] | None = None


@dataclass(frozen=True, slots=True)
class FinalizeRun:
    """Transition from Running to Finalized after best checkpoint evaluation."""

    best_epoch: int
    best_metric: float | None
    stale_count: int
    step_seconds: float
    examples: int


@dataclass(frozen=True, slots=True)
class CompleteRun:
    """Transition from Finalized to terminal Completed."""

    summary: Mapping[str, Any]


ProgressEvent = StartRun | RecordEpoch | FinalizeRun | CompleteRun


@dataclass(frozen=True, slots=True)
class PersistSnapshot:
    phase: Literal["training", "final"]
    slot: int
    status: Literal["running"] = "running"


@dataclass(frozen=True, slots=True)
class PersistCompleted:
    slot: int
    summary: Mapping[str, Any]


ProgressEffect = PersistSnapshot | PersistCompleted


def step(
    state: ProgressState, event: ProgressEvent
) -> tuple[ProgressState, ProgressEffect]:
    """Exhaustive deterministic transition function for the progress FSM."""
    match (state, event):
        case (Idle(), StartRun()):
            next_state = Running(
                epoch=0,
                best_epoch=0,
                best_metric=None,
                stale_count=0,
                elapsed_seconds=0.0,
                last_step_seconds=0.0,
                examples_per_second=0.0,
                history=(),
                slot=0,
            )
            return next_state, PersistSnapshot(phase="training", slot=0)
        case (Running() as current, RecordEpoch() as ev):
            if ev.epoch <= current.epoch:
                raise ProgressError(
                    f"epoch must advance strictly: {ev.epoch} <= {current.epoch}"
                )
            next_slot = 1 - current.slot
            step_sec = max(0.0, float(ev.step_seconds))
            rate = (
                float(ev.examples) / step_sec
                if ev.examples > 0 and step_sec > 0.0
                else 0.0
            )
            next_history = (
                current.history + (dict(ev.history_row),)
                if ev.history_row is not None
                else current.history
            )
            next_state = Running(
                epoch=int(ev.epoch),
                best_epoch=int(ev.best_epoch),
                best_metric=ev.best_metric,
                stale_count=int(ev.stale_count),
                elapsed_seconds=current.elapsed_seconds + step_sec,
                last_step_seconds=step_sec,
                examples_per_second=rate,
                history=next_history,
                slot=next_slot,
            )
            return next_state, PersistSnapshot(phase="training", slot=next_slot)
        case (Running() as current, FinalizeRun() as ev):
            next_slot = 1 - current.slot
            step_sec = max(0.0, float(ev.step_seconds))
            rate = (
                float(ev.examples) / step_sec
                if ev.examples > 0 and step_sec > 0.0
                else 0.0
            )
            next_state = Finalized(
                epoch=int(ev.best_epoch),
                best_epoch=int(ev.best_epoch),
                best_metric=ev.best_metric,
                stale_count=int(ev.stale_count),
                elapsed_seconds=current.elapsed_seconds + step_sec,
                last_step_seconds=step_sec,
                examples_per_second=rate,
                history=current.history,
                slot=next_slot,
            )
            return next_state, PersistSnapshot(phase="final", slot=next_slot)
        case (Finalized() as current, CompleteRun() as ev):
            summary = dict(ev.summary)
            next_state = Completed(
                best_epoch=current.best_epoch,
                elapsed_seconds=current.elapsed_seconds,
                history=current.history,
                summary=summary,
                slot=current.slot,
            )
            return next_state, PersistCompleted(slot=current.slot, summary=summary)
        case _:
            raise ProgressError(
                f"invalid progress transition from {type(state).__name__} "
                f"on {type(event).__name__}"
            )


@dataclass(frozen=True, slots=True)
class TrainingSnapshot:
    """Immutable validated progress snapshot persisted to disk."""

    progress_format_version: int
    identity: Mapping[str, Any]
    phase: Literal["training", "final"]
    epoch: int
    best_epoch: int
    best_metric: float | None
    stale_count: int
    elapsed_seconds: float
    last_step_seconds: float
    examples_per_second: float
    model_state_dict: Mapping[str, torch.Tensor]
    optimizer_state_dict: Mapping[str, Any] | None
    best_state: Mapping[str, torch.Tensor] | None
    history: tuple[dict[str, float | str], ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "progress_format_version": self.progress_format_version,
            "identity": dict(self.identity),
            "phase": self.phase,
            "epoch": self.epoch,
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
            "stale_count": self.stale_count,
            "elapsed_seconds": self.elapsed_seconds,
            "last_step_seconds": self.last_step_seconds,
            "examples_per_second": self.examples_per_second,
            "model_state_dict": dict(self.model_state_dict),
            "optimizer_state_dict": (
                None
                if self.optimizer_state_dict is None
                else dict(self.optimizer_state_dict)
            ),
            "best_state": None if self.best_state is None else dict(self.best_state),
            "history": [dict(row) for row in self.history],
        }

    @classmethod
    def from_payload(cls, value: Any) -> "TrainingSnapshot":
        if not isinstance(value, Mapping) or frozenset(value.keys()) != _SNAPSHOT_KEYS:
            raise ProgressError("progress state keys are invalid")
        version = value["progress_format_version"]
        if type(version) is not int or version != PROGRESS_FORMAT_VERSION:
            raise ProgressError("unsupported progress format version")
        if not isinstance(value["identity"], Mapping):
            raise ProgressError("progress identity is invalid")
        phase = value["phase"]
        if phase not in ("training", "final"):
            raise ProgressError("progress phase is invalid")
        epoch = value["epoch"]
        best_epoch = value["best_epoch"]
        stale_count = value["stale_count"]
        if (
            type(epoch) is not int
            or epoch < 0
            or type(best_epoch) is not int
            or best_epoch < 0
            or type(stale_count) is not int
            or stale_count < 0
        ):
            raise ProgressError("progress integer counters are invalid")
        best_metric = value["best_metric"]
        if best_metric is not None and (
            isinstance(best_metric, bool) or not isinstance(best_metric, (int, float))
        ):
            raise ProgressError("progress best_metric is invalid")
        for time_key in ("elapsed_seconds", "last_step_seconds", "examples_per_second"):
            metric = value[time_key]
            if (
                isinstance(metric, bool)
                or not isinstance(metric, (int, float))
                or not np.isfinite(float(metric))
                or float(metric) < 0.0
            ):
                raise ProgressError(f"progress {time_key} is invalid")
        if not isinstance(value["model_state_dict"], Mapping):
            raise ProgressError("progress model state is invalid")
        if value["optimizer_state_dict"] is not None and not isinstance(
            value["optimizer_state_dict"], Mapping
        ):
            raise ProgressError("progress optimizer state is invalid")
        if value["best_state"] is not None and not isinstance(
            value["best_state"], Mapping
        ):
            raise ProgressError("progress best state is invalid")
        if not isinstance(value["history"], (list, tuple)):
            raise ProgressError("progress history is invalid")
        _validate_tree(value)
        return cls(
            progress_format_version=version,
            identity=dict(value["identity"]),
            phase=phase,
            epoch=epoch,
            best_epoch=best_epoch,
            best_metric=None if best_metric is None else float(best_metric),
            stale_count=stale_count,
            elapsed_seconds=float(value["elapsed_seconds"]),
            last_step_seconds=float(value["last_step_seconds"]),
            examples_per_second=float(value["examples_per_second"]),
            model_state_dict=dict(value["model_state_dict"]),
            optimizer_state_dict=(
                None
                if value["optimizer_state_dict"] is None
                else dict(value["optimizer_state_dict"])
            ),
            best_state=None if value["best_state"] is None else dict(value["best_state"]),
            history=tuple(dict(row) for row in value["history"]),
        )


def _primitive(value: Any) -> Any:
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
        if (value.is_floating_point() or value.is_complex()) and not bool(
            torch.isfinite(value).all()
        ):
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
    if array.size > 0:
        digest.update(memoryview(array).cast("B"))


def _split_identity(split: ExampleSplit) -> dict[str, Any]:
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
        for field_name in (
            "inputs",
            "static_inputs",
            "targets",
            "start_bar",
            "end_bar",
            "target_end_bar",
            "end_time_ns",
        ):
            _hash_array(digest, getattr(split, field_name))
    _hash_array(digest, data.normalizer.feature_center)
    _hash_array(digest, data.normalizer.feature_scale)
    assert data.normalizer.static_center is not None
    assert data.normalizer.static_scale is not None
    _hash_array(digest, data.normalizer.static_center)
    _hash_array(digest, data.normalizer.static_scale)
    digest.update(repr(float(data.normalizer.target_scale)).encode("ascii"))
    digest.update(repr(float(data.normalizer.target_center)).encode("ascii"))
    return digest.hexdigest()


@functools.lru_cache(maxsize=8)
def _cached_git_head(repo_dir: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def source_identity(cwd: str | Path | None = None) -> dict[str, str] | None:
    repo_cwd = str(Path(__file__).resolve().parents[2] if cwd is None else Path(cwd))
    commit = _cached_git_head(repo_cwd)
    return {"git_commit": commit} if commit else None


def build_run_identity(
    config: RunConfig,
    data: PreparedData,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
    raw_data_sha256: str | None = None,
    source_identity_override: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    explicit_source = kwargs.pop("source_identity", source_identity_override)
    if kwargs:
        raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
    source = (
        dict(explicit_source) if explicit_source is not None else source_identity()
    )
    data_identity: dict[str, Any] = {
        "raw_data_sha256": raw_data_sha256,
        "prepared_data_sha256": prepared_data_fingerprint(data),
        "exchange": exchange,
        "symbol": symbol,
        "window_feature_names": window_feature_names_for_config(config),
        "static_feature_names": static_feature_names_for_config(config),
        "feature_names": feature_names_for_config(config),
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


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _atomic_torch(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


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
    """Own one output directory's rotating atomic intermediate state."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.state_path = self.root / _STATE_FILENAMES[0]
        self.manifest_path = self.root / MANIFEST_FILENAME
        self.state: ProgressState = Idle()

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

    def prepare(
        self,
        identity: Mapping[str, Any],
        *,
        resume: bool,
    ) -> TrainingSnapshot | None:
        if resume:
            if not self.manifest_path.exists():
                raise ProgressError(
                    f"--resume requires progress.json in {self.root}"
                )
            manifest = self.read_manifest()
            status = manifest.get("status")
            if status == "complete":
                raise ProgressError("progress is already complete")
            if status != "running":
                raise ProgressError("progress manifest status is invalid")
            snapshot = self.load_state(identity)
            slot_name = self._manifest_state_path(manifest).name
            slot = 0 if slot_name == _STATE_FILENAMES[0] else 1
            if snapshot.phase == "final":
                self.state = Finalized(
                    epoch=snapshot.epoch,
                    best_epoch=snapshot.best_epoch,
                    best_metric=snapshot.best_metric,
                    stale_count=snapshot.stale_count,
                    elapsed_seconds=snapshot.elapsed_seconds,
                    last_step_seconds=snapshot.last_step_seconds,
                    examples_per_second=snapshot.examples_per_second,
                    history=snapshot.history,
                    slot=slot,
                )
            else:
                self.state = Running(
                    epoch=snapshot.epoch,
                    best_epoch=snapshot.best_epoch,
                    best_metric=snapshot.best_metric,
                    stale_count=snapshot.stale_count,
                    elapsed_seconds=snapshot.elapsed_seconds,
                    last_step_seconds=snapshot.last_step_seconds,
                    examples_per_second=snapshot.examples_per_second,
                    history=snapshot.history,
                    slot=slot,
                )
            return snapshot

        if self.manifest_path.exists() or any(
            path.exists() or path.is_symlink() for path in self._state_paths()
        ):
            raise ProgressError(
                f"progress already exists; choose a new output or --resume: {self.manifest_path}"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = Idle()
        return None

    def load_state(
        self,
        expected_identity: Mapping[str, Any] | None = None,
    ) -> TrainingSnapshot:
        manifest = self.read_manifest()
        if manifest.get("progress_format_version") != PROGRESS_FORMAT_VERSION:
            raise ProgressError("unsupported progress manifest version")
        if manifest.get("status") not in {"running", "complete"}:
            raise ProgressError("progress manifest status is invalid")
        manifest_identity = manifest.get("identity")
        if not isinstance(manifest_identity, Mapping):
            raise ProgressError("progress manifest identity is invalid")
        if manifest.get("identity_sha256") != identity_digest(manifest_identity):
            raise ProgressError("progress manifest identity digest is invalid")
        state_path = self._manifest_state_path(manifest)
        try:
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
        except (
            OSError,
            RuntimeError,
            ValueError,
            EOFError,
            pickle.UnpicklingError,
        ) as error:
            raise ProgressError("progress binary state is unreadable") from error
        snapshot = TrainingSnapshot.from_payload(payload)
        state_identity = snapshot.identity
        compatible = _canonical(manifest_identity) == _canonical(state_identity) and (
            expected_identity is None
            or _canonical(state_identity) == _canonical(expected_identity)
        )
        if not compatible:
            raise ProgressError("progress identity does not match this run")
        return snapshot

    def apply(
        self,
        event: ProgressEvent,
        *,
        identity: Mapping[str, Any],
        model_state_dict: Mapping[str, torch.Tensor],
        optimizer_state_dict: Mapping[str, Any] | None = None,
        best_state: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        next_state, effect = step(self.state, event)
        if isinstance(effect, PersistSnapshot):
            assert isinstance(next_state, (Running, Finalized))
            state_path = self.root / _STATE_FILENAMES[effect.slot]
            snapshot = TrainingSnapshot(
                progress_format_version=PROGRESS_FORMAT_VERSION,
                identity=identity,
                phase=effect.phase,
                epoch=next_state.epoch,
                best_epoch=next_state.best_epoch,
                best_metric=next_state.best_metric,
                stale_count=next_state.stale_count,
                elapsed_seconds=next_state.elapsed_seconds,
                last_step_seconds=next_state.last_step_seconds,
                examples_per_second=next_state.examples_per_second,
                model_state_dict=model_state_dict,
                optimizer_state_dict=optimizer_state_dict,
                best_state=best_state,
                history=next_state.history,
            )
            payload = snapshot.to_payload()
            _validate_tree(payload)
            _atomic_torch(state_path, payload)
            manifest = {
                "progress_format_version": PROGRESS_FORMAT_VERSION,
                "status": effect.status,
                "phase": effect.phase,
                "epoch": next_state.epoch,
                "best_epoch": next_state.best_epoch,
                "elapsed_seconds": next_state.elapsed_seconds,
                "last_step_seconds": next_state.last_step_seconds,
                "epoch_duration_seconds": next_state.last_step_seconds,
                "examples_per_second": next_state.examples_per_second,
                "state_path": state_path.name,
                "identity": dict(identity),
                "identity_sha256": identity_digest(identity),
            }
            _atomic_json(self.manifest_path, manifest)
            self.state_path = state_path
            self.state = next_state
            return manifest
        assert isinstance(effect, PersistCompleted)
        raise ProgressError("use mark_complete for CompleteRun transitions")

    def mark_complete(self, *, summary: Mapping[str, Any] | None = None) -> None:
        manifest = self.read_manifest()
        if manifest.get("status") == "complete":
            return
        snapshot = self.load_state()
        slot_name = self._manifest_state_path(manifest).name
        slot = 0 if slot_name == _STATE_FILENAMES[0] else 1
        if isinstance(self.state, Idle):
            self.state = Finalized(
                epoch=snapshot.epoch,
                best_epoch=snapshot.best_epoch,
                best_metric=snapshot.best_metric,
                stale_count=snapshot.stale_count,
                elapsed_seconds=snapshot.elapsed_seconds,
                last_step_seconds=snapshot.last_step_seconds,
                examples_per_second=snapshot.examples_per_second,
                history=snapshot.history,
                slot=slot,
            )
        summary_dict = {} if summary is None else dict(summary)
        if summary is not None:
            _validate_tree(summary_dict, "summary")
        next_state, _ = step(self.state, CompleteRun(summary=summary_dict))
        manifest["status"] = "complete"
        manifest["phase"] = snapshot.phase
        manifest["epoch"] = int(snapshot.epoch)
        if summary is not None:
            manifest["summary"] = summary_dict
        _atomic_json(self.manifest_path, manifest)
        self.state = next_state

    def _state_paths(self) -> tuple[Path, ...]:
        return tuple(self.root / name for name in _STATE_FILENAMES)

    def _manifest_state_path(self, manifest: Mapping[str, Any]) -> Path:
        state_name = manifest.get("state_path", _STATE_FILENAMES[0])
        if not isinstance(state_name, str) or state_name not in _STATE_FILENAMES:
            raise ProgressError("progress state path is not an allowed generation")
        state_path = self.root / state_name
        try:
            if state_path.resolve().parent != self.root.resolve():
                raise ProgressError(
                    "progress state path is outside the output directory"
                )
        except (OSError, RuntimeError) as error:
            raise ProgressError("progress state path is invalid") from error
        self.state_path = state_path
        return state_path


def clone_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ProgressError("model state dictionaries must contain tensors")
        result[name] = value.detach().cpu().clone()
    return result


def cpu_tree(value: Any) -> Any:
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
    "CompleteRun",
    "Completed",
    "Finalized",
    "FinalizeRun",
    "Idle",
    "MANIFEST_FILENAME",
    "PROGRESS_FORMAT_VERSION",
    "PersistCompleted",
    "PersistSnapshot",
    "ProgressEffect",
    "ProgressError",
    "ProgressEvent",
    "ProgressState",
    "ProgressStore",
    "RecordEpoch",
    "Running",
    "STATE_FILENAME",
    "StartRun",
    "TrainingSnapshot",
    "build_run_identity",
    "canonical_config_identity",
    "clone_state_dict",
    "cpu_tree",
    "identity_digest",
    "prepared_data_fingerprint",
    "sha256_file",
    "source_identity",
    "step",
]
