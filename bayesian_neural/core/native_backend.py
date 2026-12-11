"""Native C11 + Apple Accelerate Data-Oriented PFP inference & training backend."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_C_SOURCE_PATH = Path(__file__).resolve().with_name("_native_pfp.c")
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"

_CACHED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED: bool = False
_LAST_LOAD_ERROR: str | None = None


class NativeAvailabilityError(RuntimeError):
    """Raised when the native C11 PFP backend cannot be compiled or loaded."""


@dataclass(frozen=True, slots=True)
class NativeOutput:
    """Analytical predictive moments returned by the native C11 engine."""

    mean: np.ndarray
    aleatoric_variance: np.ndarray
    epistemic_variance: np.ndarray
    total_variance: np.ndarray

    @property
    def location(self) -> np.ndarray:
        return self.mean

    @property
    def total_std(self) -> np.ndarray:
        return np.sqrt(self.total_variance)


def _source_digest() -> str:
    data = _C_SOURCE_PATH.read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


def _default_cache_path() -> Path:
    digest = _source_digest()
    env_dir = os.environ.get("BAYESIAN_NEURAL_CACHE_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".cache" / "bayesian_neural"
    try:
        base.mkdir(parents=True, exist_ok=True)
        probe = base / ".write_probe"
        probe.touch()
        probe.unlink(missing_ok=True)
    except OSError:
        base = Path(tempfile.gettempdir()) / "bayesian_neural_native"
        base.mkdir(parents=True, exist_ok=True)
    return base / f"_native_pfp_{digest}_{sys.platform}_{os.uname().machine}{_LIB_EXT}"


def _find_compiler() -> str | None:
    candidates = ("/usr/bin/clang", "clang", "gcc", "cc")
    for cand in candidates:
        path = Path(cand)
        if path.is_absolute():
            if path.exists() and os.access(path, os.X_OK):
                return str(path)
        else:
            from shutil import which

            found = which(cand)
            if found:
                return found
    return None


def build_native_library(
    output_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Compile `_native_pfp.c` into a shared library without unsafe `-ffast-math`."""
    if not _C_SOURCE_PATH.exists():
        raise NativeAvailabilityError(f"Missing C source file: {_C_SOURCE_PATH}")

    target = _default_cache_path() if output_path is None else Path(output_path)
    if not force and target.exists() and target.stat().st_mtime >= _C_SOURCE_PATH.stat().st_mtime:
        return target

    if sys.platform != "darwin" and os.environ.get("BAYESIAN_NEURAL_ENABLE_PORTABLE_C", "0") != "1":
        # On macOS, Apple Accelerate (AMX + vForce) is guaranteed when Xcode CLT is present.
        # On non-macOS, allow compilation if explicitly enabled or compiler is available.
        pass

    compiler = _find_compiler()
    if compiler is None:
        raise NativeAvailabilityError("No C11 compiler (clang/gcc) found")

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=".tmp_native_pfp_", suffix=_LIB_EXT
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd = [compiler, "-std=c11", "-O3", "-fno-math-errno", "-ffp-contract=fast"]
        if sys.platform == "darwin":
            cmd.extend(["-mcpu=native", "-shared", "-fPIC", "-framework", "Accelerate"])
        else:
            cmd.extend(["-shared", "-fPIC", "-lm"])
        cmd.extend([str(_C_SOURCE_PATH), "-o", str(tmp_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise NativeAvailabilityError(
                f"Failed to compile {_C_SOURCE_PATH.name}: {proc.stderr.strip()}"
            )
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_void_p = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float

    lib.npfp_engine_create.argtypes = [
        c_i32,  # window_size
        c_i32,  # num_features
        c_i32,  # num_static
        c_i32,  # num_layers
        c_i32_p,  # layer_widths
        c_i32,  # use_summary_skip
        c_f32,  # std_floor
        c_f32,  # variance_floor
        c_f32,  # stein_alpha
        c_f32,  # input_leak
        c_i32,  # initial_batch_cap
    ]
    lib.npfp_engine_create.restype = c_void_p

    lib.npfp_engine_destroy.argtypes = [c_void_p]
    lib.npfp_engine_destroy.restype = None

    lib.npfp_engine_set_layer_weights.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_engine_set_layer_weights.restype = None

    lib.npfp_engine_set_summary_weights.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_engine_set_summary_weights.restype = None

    lib.npfp_engine_finalize_weights.argtypes = [c_void_p]
    lib.npfp_engine_finalize_weights.restype = None

    lib.npfp_forward.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_forward.restype = c_i32

    lib.npfp_forward_precomputed.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_forward_precomputed.restype = c_i32

    lib.npfp_precompute_inputs.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_precompute_inputs.restype = c_i32

    lib.npfp_trainer_create.argtypes = [c_void_p, c_i32, c_f32_p, c_f32, c_f32]
    lib.npfp_trainer_create.restype = c_void_p

    lib.npfp_trainer_destroy.argtypes = [c_void_p]
    lib.npfp_trainer_destroy.restype = None

    lib.npfp_trainer_set_layer_params.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_trainer_set_layer_params.restype = None

    lib.npfp_trainer_get_layer_params.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    lib.npfp_trainer_get_layer_params.restype = None

    lib.npfp_train_step.argtypes = [
        c_void_p,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_i32,
        c_f32,
        c_f32,
        c_f32,
        c_f32,
        c_f32,
        c_f32,
        c_i32,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.npfp_train_step.restype = c_i32

    lib.npfp_trainer_train_epoch.argtypes = [
        c_void_p,
        c_i32,
        c_i32,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_i32,
        c_f32,
        c_f32,
        c_f32,
        c_f32,
        c_f32,
        c_f32,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.npfp_trainer_train_epoch.restype = c_i32

    lib.npfp_trainer_eb_update.argtypes = [c_void_p, c_f32]
    lib.npfp_trainer_eb_update.restype = None

    lib.npfp_trainer_get_prior_std.argtypes = [c_void_p, c_i32]
    lib.npfp_trainer_get_prior_std.restype = c_f32
    return lib


def load_native_library(*, force_rebuild: bool = False) -> ctypes.CDLL:
    """Load (and auto-compile if needed) the native C11 PFP shared library."""
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LAST_LOAD_ERROR
    if _CACHED_LIB is not None and not force_rebuild:
        return _CACHED_LIB

    _LOAD_ATTEMPTED = True
    local_lib = _C_SOURCE_PATH.with_name(f"_native_pfp{_LIB_EXT}")
    try:
        if (
            not force_rebuild
            and local_lib.exists()
            and local_lib.stat().st_mtime >= _C_SOURCE_PATH.stat().st_mtime
        ):
            lib_path = local_lib
        else:
            lib_path = build_native_library(force=force_rebuild)
        lib = ctypes.CDLL(str(lib_path))
        _CACHED_LIB = _configure_signatures(lib)
        _LAST_LOAD_ERROR = None
        return _CACHED_LIB
    except Exception as exc:
        _LAST_LOAD_ERROR = str(exc)
        raise NativeAvailabilityError(str(exc)) from exc


def is_native_available() -> bool:
    """Return True if the C11 + Accelerate library builds and loads cleanly."""
    if sys.platform != "darwin" and os.environ.get("BAYESIAN_NEURAL_ENABLE_PORTABLE_C", "0") != "1":
        # Check compiler availability; on Linux without Accelerate, only load if already built or explicitly enabled.
        local_lib = _C_SOURCE_PATH.with_name(f"_native_pfp{_LIB_EXT}")
        if not local_lib.exists() and _find_compiler() is None:
            return False
    try:
        load_native_library()
        return True
    except NativeAvailabilityError:
        return False


def last_load_error() -> str | None:
    """Return the last load/compile error string if unavailable, else None."""
    return _LAST_LOAD_ERROR


_F32_DTYPE = np.dtype(np.float32)


def _as_f32_c(arr: Any) -> np.ndarray:
    """Return a C-contiguous float32 NumPy view (zero-copy when already matching)."""
    if isinstance(arr, np.ndarray):
        if arr.dtype == _F32_DTYPE and arr.flags.c_contiguous:
            return arr
        return np.ascontiguousarray(arr, dtype=_F32_DTYPE)
    # Accept torch.Tensor without importing torch unconditionally at module import time.
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.ascontiguousarray(arr, dtype=_F32_DTYPE)


def _f32_ptr(arr: np.ndarray | None) -> int:
    if arr is None:
        return 0
    return int(arr.ctypes.data)


class NativePfpEngine:
    """Zero-allocation C11 + Apple Accelerate analytical PFP inference engine."""

    def __init__(
        self,
        *,
        window_size: int = 61,
        num_features: int = 6,
        num_static: int = 0,
        hidden_sizes: tuple[int, ...] = (64, 32),
        use_summary_skip: bool = True,
        std_floor: float = 1e-4,
        variance_floor: float = 1e-6,
        stein_alpha: float = 0.10,
        input_leak: float = 0.05,
        initial_batch_cap: int = 256,
    ) -> None:
        self._lib = load_native_library()
        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.num_static = int(num_static)
        self.hidden_sizes = tuple(int(w) for w in hidden_sizes)
        self.use_summary_skip = bool(use_summary_skip)
        self.std_floor = float(std_floor)
        self.variance_floor = float(variance_floor)
        self.stein_alpha = float(stein_alpha)
        self.input_leak = float(input_leak)
        self.in_width = self.window_size * self.num_features + self.num_static
        self.layer_widths = (self.in_width, *self.hidden_sizes, 2)
        self.num_layers = len(self.layer_widths) - 1
        self.summary_dim = (
            3 * self.num_features + 2 * self.num_static if self.use_summary_skip else 0
        )
        self.vov_dim = (
            2 * self.num_features + (3 if self.num_static > 0 else 0)
            if self.use_summary_skip
            else 0
        )

        widths_arr = (ctypes.c_int32 * len(self.layer_widths))(*self.layer_widths)
        ptr = self._lib.npfp_engine_create(
            self.window_size,
            self.num_features,
            self.num_static,
            self.num_layers,
            widths_arr,
            1 if self.use_summary_skip else 0,
            self.std_floor,
            self.variance_floor,
            self.stein_alpha,
            self.input_leak,
            int(initial_batch_cap),
        )
        if not ptr:
            raise MemoryError("Failed to allocate native PFP engine")
        self._ptr: int | None = int(ptr)
        self._handle = ctypes.c_void_p(self._ptr)
        self._c_void_p = ctypes.c_void_p
        self._destroy_fn = self._lib.npfp_engine_destroy
        self._fn_forward = self._lib.npfp_forward
        self._fn_forward_precomputed = self._lib.npfp_forward_precomputed
        self._fn_precompute = self._lib.npfp_precompute_inputs

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._destroy_fn(self._c_void_p(ptr))
            self._ptr = None
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        self.close()

    @property
    def handle(self) -> ctypes.c_void_p:
        if not self._ptr:
            raise RuntimeError("NativePfpEngine has been closed")
        return ctypes.c_void_p(self._ptr)

    def set_layer_weights(
        self,
        layer_idx: int,
        w_mu: np.ndarray,
        w_rho: np.ndarray,
        b_mu: np.ndarray,
        b_rho: np.ndarray,
    ) -> None:
        self._lib.npfp_engine_set_layer_weights(
            self.handle,
            int(layer_idx),
            _f32_ptr(_as_f32_c(w_mu)),
            _f32_ptr(_as_f32_c(w_rho)),
            _f32_ptr(_as_f32_c(b_mu)),
            _f32_ptr(_as_f32_c(b_rho)),
        )

    def set_summary_weights(
        self,
        summary_mean: np.ndarray,
        summary_whiten: np.ndarray,
        skip_w_mu: np.ndarray,
        skip_w_rho: np.ndarray,
        skip_b_mu: np.ndarray,
        skip_b_rho: np.ndarray,
        vov_w_mu: np.ndarray,
        vov_w_rho: np.ndarray,
        vov_b_mu: np.ndarray,
        vov_b_rho: np.ndarray,
    ) -> None:
        if not self.use_summary_skip:
            return
        self._lib.npfp_engine_set_summary_weights(
            self.handle,
            _f32_ptr(_as_f32_c(summary_mean)),
            _f32_ptr(_as_f32_c(summary_whiten)),
            _f32_ptr(_as_f32_c(skip_w_mu)),
            _f32_ptr(_as_f32_c(skip_w_rho)),
            _f32_ptr(_as_f32_c(skip_b_mu)),
            _f32_ptr(_as_f32_c(skip_b_rho)),
            _f32_ptr(_as_f32_c(vov_w_mu)),
            _f32_ptr(_as_f32_c(vov_w_rho)),
            _f32_ptr(_as_f32_c(vov_b_mu)),
            _f32_ptr(_as_f32_c(vov_b_rho)),
        )

    def finalize_weights(self) -> None:
        self._lib.npfp_engine_finalize_weights(self.handle)

    @classmethod
    def from_pytorch_model(cls, model: Any, *, initial_batch_cap: int = 256) -> NativePfpEngine:
        """Create and pack a NativePfpEngine from a PyTorch BayesianReturnModel."""
        num_static = int(getattr(model, "num_static_features", 0))
        engine = cls(
            window_size=int(model.window_size),
            num_features=int(model.num_features),
            num_static=num_static,
            hidden_sizes=tuple(int(w) for w in model.hidden_sizes),
            use_summary_skip=bool(model.use_summary_skip),
            std_floor=float(model.std_floor),
            variance_floor=float(model.variance_floor),
            stein_alpha=float(model.stein_alpha),
            input_leak=float(model.input_leak),
            initial_batch_cap=initial_batch_cap,
        )
        engine.sync_from_pytorch_model(model)
        return engine

    def sync_from_pytorch_model(self, model: Any) -> None:
        """Pack current weights from a PyTorch BayesianReturnModel into C arena."""
        for idx, layer in enumerate(model.bnn_layers):
            self.set_layer_weights(
                idx,
                _as_f32_c(layer.weight_mu),
                _as_f32_c(layer.weight_rho),
                _as_f32_c(layer.bias_mu),
                _as_f32_c(layer.bias_rho),
            )
        if self.use_summary_skip and model.summary_skip is not None:
            s_layer = model.summary_skip
            v_layer = model.vov_head
            self.set_summary_weights(
                _as_f32_c(model.summary_mean),
                _as_f32_c(model.summary_whiten),
                _as_f32_c(s_layer.weight_mu),
                _as_f32_c(s_layer.weight_rho),
                _as_f32_c(s_layer.bias_mu),
                _as_f32_c(s_layer.bias_rho),
                _as_f32_c(v_layer.weight_mu),
                _as_f32_c(v_layer.weight_rho),
                _as_f32_c(v_layer.bias_mu),
                _as_f32_c(v_layer.bias_rho),
            )
        self.finalize_weights()

    def predict_into(
        self,
        window_inputs: np.ndarray,
        static_inputs: np.ndarray | None = None,
        *,
        out_mean: np.ndarray,
        out_aleatoric: np.ndarray,
        out_epistemic: np.ndarray,
        out_total: np.ndarray,
        window_variance: np.ndarray | None = None,
        static_variance: np.ndarray | None = None,
    ) -> None:
        """Zero-allocation forward pass writing directly into caller-owned arrays."""
        if not self._ptr:
            raise RuntimeError("NativePfpEngine has been closed")
        win = _as_f32_c(window_inputs)
        if win.ndim != 3 or win.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(
                f"expected window_inputs [B, {self.window_size}, {self.num_features}], got {win.shape}"
            )
        batch = int(win.shape[0])
        stat = None
        if self.num_static > 0:
            if static_inputs is None:
                raise ValueError(f"static_inputs required (num_static={self.num_static})")
            stat = _as_f32_c(static_inputs)
            if stat.shape != (batch, self.num_static):
                raise ValueError(
                    f"expected static_inputs [{batch}, {self.num_static}], got {stat.shape}"
                )
        wvar = None if window_variance is None else _as_f32_c(window_variance)
        svar = None if static_variance is None else _as_f32_c(static_variance)

        rc = self._fn_forward(
            self._handle,
            batch,
            win.ctypes.data,
            0 if stat is None else stat.ctypes.data,
            0 if wvar is None else wvar.ctypes.data,
            0 if svar is None else svar.ctypes.data,
            out_mean.ctypes.data,
            out_aleatoric.ctypes.data,
            out_epistemic.ctypes.data,
            out_total.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"npfp_forward failed with code {rc}")

    def predict_numpy(
        self,
        window_inputs: np.ndarray,
        static_inputs: np.ndarray | None = None,
        *,
        window_variance: np.ndarray | None = None,
        static_variance: np.ndarray | None = None,
    ) -> NativeOutput:
        """Run analytical PFP forward inference and return contiguous float32 arrays."""
        win = _as_f32_c(window_inputs)
        batch = int(win.shape[0])
        out_mean = np.empty(batch, dtype=np.float32)
        out_ale = np.empty(batch, dtype=np.float32)
        out_epi = np.empty(batch, dtype=np.float32)
        out_tot = np.empty(batch, dtype=np.float32)
        self.predict_into(
            win,
            static_inputs,
            out_mean=out_mean,
            out_aleatoric=out_ale,
            out_epistemic=out_epi,
            out_total=out_tot,
            window_variance=window_variance,
            static_variance=static_variance,
        )
        return NativeOutput(out_mean, out_ale, out_epi, out_tot)

    def predict_precomputed_into(
        self,
        flat_bounded: np.ndarray,
        summary_x: np.ndarray | None = None,
        vov_x: np.ndarray | None = None,
        *,
        out_mean: np.ndarray,
        out_aleatoric: np.ndarray,
        out_epistemic: np.ndarray,
        out_total: np.ndarray,
    ) -> None:
        """Zero-allocation forward pass on precomputed input features."""
        if not self._ptr:
            raise RuntimeError("NativePfpEngine has been closed")
        fb = _as_f32_c(flat_bounded)
        if fb.ndim != 2 or fb.shape[1] != self.in_width:
            raise ValueError(f"expected flat_bounded [B, {self.in_width}], got {fb.shape}")
        batch = int(fb.shape[0])
        sx = None if summary_x is None else _as_f32_c(summary_x)
        vx = None if vov_x is None else _as_f32_c(vov_x)
        rc = self._fn_forward_precomputed(
            self._handle,
            batch,
            fb.ctypes.data,
            0 if sx is None else sx.ctypes.data,
            0 if vx is None else vx.ctypes.data,
            out_mean.ctypes.data,
            out_aleatoric.ctypes.data,
            out_epistemic.ctypes.data,
            out_total.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"npfp_forward_precomputed failed with code {rc}")

    def predict_precomputed(
        self,
        flat_bounded: np.ndarray,
        summary_x: np.ndarray | None = None,
        vov_x: np.ndarray | None = None,
    ) -> NativeOutput:
        """Run analytical PFP forward inference from precomputed input features."""
        fb = _as_f32_c(flat_bounded)
        batch = int(fb.shape[0])
        out_mean = np.empty(batch, dtype=np.float32)
        out_ale = np.empty(batch, dtype=np.float32)
        out_epi = np.empty(batch, dtype=np.float32)
        out_tot = np.empty(batch, dtype=np.float32)
        self.predict_precomputed_into(
            fb,
            summary_x,
            vov_x,
            out_mean=out_mean,
            out_aleatoric=out_ale,
            out_epistemic=out_epi,
            out_total=out_tot,
        )
        return NativeOutput(out_mean, out_ale, out_epi, out_tot)

    def predict_torch(
        self,
        window_inputs: Any,
        static_inputs: Any = None,
        *,
        window_variance: Any = None,
        static_variance: Any = None,
    ) -> Any:
        """Run analytical PFP inference accepting and returning PyTorch CPU tensors."""
        import torch

        out = self.predict_numpy(
            window_inputs,
            static_inputs,
            window_variance=window_variance,
            static_variance=static_variance,
        )
        return (
            torch.from_numpy(out.mean),
            torch.from_numpy(out.aleatoric_variance),
            torch.from_numpy(out.epistemic_variance),
            torch.from_numpy(out.total_variance),
        )

    def precompute_inputs(
        self,
        window_inputs: np.ndarray,
        static_inputs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Precompute contiguous flat_bounded, whitened summary_x, and vov_x arrays."""
        win = _as_f32_c(window_inputs)
        if win.ndim != 3 or win.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(
                f"expected window_inputs [B, {self.window_size}, {self.num_features}], got {win.shape}"
            )
        batch = int(win.shape[0])
        stat = None
        if self.num_static > 0:
            if static_inputs is None:
                raise ValueError(f"static_inputs required (num_static={self.num_static})")
            stat = _as_f32_c(static_inputs)
            if stat.shape != (batch, self.num_static):
                raise ValueError(
                    f"expected static_inputs [{batch}, {self.num_static}], got {stat.shape}"
                )
        flat_b = np.empty((batch, self.in_width), dtype=np.float32)
        sum_x = (
            np.empty((batch, self.summary_dim), dtype=np.float32) if self.use_summary_skip else None
        )
        vov_x = np.empty((batch, self.vov_dim), dtype=np.float32) if self.use_summary_skip else None
        rc = self._lib.npfp_precompute_inputs(
            self.handle,
            batch,
            _f32_ptr(win),
            _f32_ptr(stat),
            _f32_ptr(flat_b),
            _f32_ptr(sum_x),
            _f32_ptr(vov_x),
        )
        if rc != 0:
            raise RuntimeError(f"npfp_precompute_inputs failed with code {rc}")
        return flat_b, sum_x, vov_x


class NativePfpTrainer:
    """Fused C11 + Accelerate training forward+backward+AdamW kernel wrapper."""

    def __init__(
        self,
        engine: NativePfpEngine,
        *,
        max_batch: int = 512,
        layer_prior_stds: tuple[float, ...],
        summary_prior_std: float = 0.25,
        vov_prior_std: float = 0.25,
    ) -> None:
        self.engine = engine
        self._lib = engine._lib
        self.max_batch = int(max_batch)
        if len(layer_prior_stds) != engine.num_layers:
            raise ValueError("layer_prior_stds length must match engine.num_layers")
        ps_arr = (ctypes.c_float * engine.num_layers)(*[float(v) for v in layer_prior_stds])
        ptr = self._lib.npfp_trainer_create(
            engine.handle,
            self.max_batch,
            ps_arr,
            float(summary_prior_std),
            float(vov_prior_std),
        )
        if not ptr:
            raise MemoryError("Failed to allocate native PFP trainer")
        self._ptr: int | None = int(ptr)
        self._c_void_p = ctypes.c_void_p
        self._destroy_fn = self._lib.npfp_trainer_destroy

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._destroy_fn(self._c_void_p(ptr))
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    @property
    def handle(self) -> ctypes.c_void_p:
        if not self._ptr:
            raise RuntimeError("NativePfpTrainer has been closed")
        return ctypes.c_void_p(self._ptr)

    @classmethod
    def from_pytorch_model(cls, model: Any, *, max_batch: int = 512) -> NativePfpTrainer:
        engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=max_batch)
        layer_priors = tuple(float(layer.prior_std.item()) for layer in model.bnn_layers)
        sum_prior = (
            float(model.summary_skip.prior_std.item()) if model.summary_skip is not None else 0.25
        )
        vov_prior = float(model.vov_head.prior_std.item()) if model.vov_head is not None else 0.25
        trainer = cls(
            engine,
            max_batch=max_batch,
            layer_prior_stds=layer_priors,
            summary_prior_std=sum_prior,
            vov_prior_std=vov_prior,
        )
        trainer.sync_from_pytorch_model(model)
        return trainer

    def sync_from_pytorch_model(self, model: Any) -> None:
        for idx, layer in enumerate(model.bnn_layers):
            self._lib.npfp_trainer_set_layer_params(
                self.handle,
                idx,
                _f32_ptr(_as_f32_c(layer.weight_mu)),
                _f32_ptr(_as_f32_c(layer.weight_rho)),
                _f32_ptr(_as_f32_c(layer.bias_mu)),
                _f32_ptr(_as_f32_c(layer.bias_rho)),
            )
        if self.engine.use_summary_skip and model.summary_skip is not None:
            s = model.summary_skip
            v = model.vov_head
            self._lib.npfp_trainer_set_layer_params(
                self.handle,
                -1,
                _f32_ptr(_as_f32_c(s.weight_mu)),
                _f32_ptr(_as_f32_c(s.weight_rho)),
                _f32_ptr(_as_f32_c(s.bias_mu)),
                _f32_ptr(_as_f32_c(s.bias_rho)),
            )
            self._lib.npfp_trainer_set_layer_params(
                self.handle,
                -2,
                _f32_ptr(_as_f32_c(v.weight_mu)),
                _f32_ptr(_as_f32_c(v.weight_rho)),
                _f32_ptr(_as_f32_c(v.bias_mu)),
                _f32_ptr(_as_f32_c(v.bias_rho)),
            )

    def get_layer_grads(
        self, layer_idx: int, out_features: int, in_features: int
    ) -> dict[str, np.ndarray]:
        gw_mu = np.empty((out_features, in_features), dtype=np.float32)
        gw_rho = np.empty((out_features, in_features), dtype=np.float32)
        gb_mu = np.empty(out_features, dtype=np.float32)
        gb_rho = np.empty(out_features, dtype=np.float32)
        null_p = 0
        self._lib.npfp_trainer_get_layer_params(
            self.handle,
            int(layer_idx),
            null_p,
            null_p,
            null_p,
            null_p,
            _f32_ptr(gw_mu),
            _f32_ptr(gw_rho),
            _f32_ptr(gb_mu),
            _f32_ptr(gb_rho),
        )
        return {
            "weight_mu": gw_mu,
            "weight_rho": gw_rho,
            "bias_mu": gb_mu,
            "bias_rho": gb_rho,
        }

    def sync_to_engine(self) -> None:
        """Copy trained weights from trainer back into the inference engine."""
        for idx, (inf, outf) in enumerate(
            zip(self.engine.layer_widths[:-1], self.engine.layer_widths[1:], strict=True)
        ):
            w_mu = np.empty((outf, inf), dtype=np.float32)
            w_rho = np.empty((outf, inf), dtype=np.float32)
            b_mu = np.empty(outf, dtype=np.float32)
            b_rho = np.empty(outf, dtype=np.float32)
            null_p = 0
            self._lib.npfp_trainer_get_layer_params(
                self.handle,
                idx,
                _f32_ptr(w_mu),
                _f32_ptr(w_rho),
                _f32_ptr(b_mu),
                _f32_ptr(b_rho),
                null_p,
                null_p,
                null_p,
                null_p,
            )
            self.engine.set_layer_weights(idx, w_mu, w_rho, b_mu, b_rho)
        if self.engine.use_summary_skip:
            sd = self.engine.summary_dim
            sw_mu = np.empty((2, sd), dtype=np.float32)
            sw_rho = np.empty((2, sd), dtype=np.float32)
            sb_mu = np.empty(2, dtype=np.float32)
            sb_rho = np.empty(2, dtype=np.float32)
            null_p = 0
            self._lib.npfp_trainer_get_layer_params(
                self.handle,
                -1,
                _f32_ptr(sw_mu),
                _f32_ptr(sw_rho),
                _f32_ptr(sb_mu),
                _f32_ptr(sb_rho),
                null_p,
                null_p,
                null_p,
                null_p,
            )
            vd = self.engine.vov_dim
            vw_mu = np.empty((1, vd), dtype=np.float32)
            vw_rho = np.empty((1, vd), dtype=np.float32)
            vb_mu = np.empty(1, dtype=np.float32)
            vb_rho = np.empty(1, dtype=np.float32)
            self._lib.npfp_trainer_get_layer_params(
                self.handle,
                -2,
                _f32_ptr(vw_mu),
                _f32_ptr(vw_rho),
                _f32_ptr(vb_mu),
                _f32_ptr(vb_rho),
                null_p,
                null_p,
                null_p,
                null_p,
            )
            self._lib.npfp_engine_set_summary_weights(
                self.engine.handle,
                _f32_ptr(None),
                _f32_ptr(None),
                _f32_ptr(sw_mu),
                _f32_ptr(sw_rho),
                _f32_ptr(sb_mu),
                _f32_ptr(sb_rho),
                _f32_ptr(vw_mu),
                _f32_ptr(vw_rho),
                _f32_ptr(vb_mu),
                _f32_ptr(vb_rho),
            )
        self.engine.finalize_weights()

    def train_step(
        self,
        flat_bounded: np.ndarray,
        summary_x: np.ndarray | None,
        vov_x: np.ndarray | None,
        targets: np.ndarray,
        *,
        loss_mode: str = "elbo_gaussian",
        student_t_df: float = 4.5,
        kl_scale: float = 0.0,
        lr: float = 1e-3,
        skip_mu_lr_scale: float = 1.0,
        rho_lr_scale: float = 1.0,
        grad_clip: float = 10.0,
        apply_step: bool = True,
    ) -> tuple[float, float, float]:
        mode_map = {
            "elbo_gaussian": 0,
            "elbo_crps": 1,
            "elbo_student_t": 2,
        }
        if loss_mode not in mode_map:
            raise ValueError(f"Unsupported loss_mode: {loss_mode}")
        fb = _as_f32_c(flat_bounded)
        sx = None if summary_x is None else _as_f32_c(summary_x)
        vx = None if vov_x is None else _as_f32_c(vov_x)
        tgt = _as_f32_c(targets).reshape(-1)
        batch = int(fb.shape[0])

        tot_l = ctypes.c_double(0.0)
        dat_l = ctypes.c_double(0.0)
        kl_l = ctypes.c_double(0.0)
        rc = self._lib.npfp_train_step(
            self.handle,
            batch,
            _f32_ptr(fb),
            _f32_ptr(sx),
            _f32_ptr(vx),
            _f32_ptr(tgt),
            mode_map[loss_mode],
            float(student_t_df),
            float(kl_scale),
            float(lr),
            float(skip_mu_lr_scale),
            float(rho_lr_scale),
            float(grad_clip),
            1 if apply_step else 0,
            ctypes.byref(tot_l),
            ctypes.byref(dat_l),
            ctypes.byref(kl_l),
        )
        if rc != 0:
            raise FloatingPointError(f"npfp_train_step failed with code {rc}")
        if batch > self.max_batch:
            self.max_batch = batch
        return float(tot_l.value), float(dat_l.value), float(kl_l.value)

    def eb_update(self, beta: float = 1.0) -> None:
        self._lib.npfp_trainer_eb_update(self.handle, float(beta))

    def train_epoch(
        self,
        flat_bounded: np.ndarray,
        summary_x: np.ndarray | None,
        vov_x: np.ndarray | None,
        targets: np.ndarray,
        *,
        batch_size: int,
        permutation: np.ndarray | None = None,
        loss_mode: str = "elbo_gaussian",
        student_t_df: float = 4.5,
        kl_scale: float = 0.0,
        lr: float = 1e-3,
        skip_mu_lr_scale: float = 1.0,
        rho_lr_scale: float = 1.0,
        grad_clip: float = 10.0,
    ) -> tuple[float, float, float]:
        """Run one fused C11 epoch gathering mini-batches by permutation in-place."""
        mode_map = {
            "elbo_gaussian": 0,
            "elbo_crps": 1,
            "elbo_student_t": 2,
        }
        if loss_mode not in mode_map:
            raise ValueError(f"Unsupported loss_mode: {loss_mode}")
        fb = _as_f32_c(flat_bounded)
        sx = None if summary_x is None else _as_f32_c(summary_x)
        vx = None if vov_x is None else _as_f32_c(vov_x)
        tgt = _as_f32_c(targets).reshape(-1)
        n_rows = int(fb.shape[0])
        if permutation is not None:
            perm_arr = np.ascontiguousarray(permutation, dtype=np.int32).reshape(-1)
            if perm_arr.shape[0] != n_rows:
                raise ValueError(f"permutation length {perm_arr.shape[0]} != {n_rows}")
            perm_ptr = int(perm_arr.ctypes.data)
        else:
            perm_arr = None
            perm_ptr = 0

        tot_l = ctypes.c_double(0.0)
        dat_l = ctypes.c_double(0.0)
        kl_l = ctypes.c_double(0.0)
        rc = self._lib.npfp_trainer_train_epoch(
            self.handle,
            n_rows,
            int(batch_size),
            perm_ptr,
            _f32_ptr(fb),
            _f32_ptr(sx),
            _f32_ptr(vx),
            _f32_ptr(tgt),
            mode_map[loss_mode],
            float(student_t_df),
            float(kl_scale),
            float(lr),
            float(skip_mu_lr_scale),
            float(rho_lr_scale),
            float(grad_clip),
            ctypes.byref(tot_l),
            ctypes.byref(dat_l),
            ctypes.byref(kl_l),
        )
        if rc != 0:
            raise FloatingPointError(f"npfp_trainer_train_epoch failed with code {rc}")
        min_tail = batch_size // 2
        needed_batch = n_rows if n_rows < batch_size else batch_size
        if n_rows > batch_size > 1:
            rem = n_rows % batch_size
            if 0 < rem < min_tail:
                needed_batch = batch_size + rem
        if needed_batch > self.max_batch:
            self.max_batch = needed_batch
        return float(tot_l.value), float(dat_l.value), float(kl_l.value)

    def snapshot_weights(self) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Capture current trainable weights from C arena."""
        snap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        null_p = 0
        specs: list[tuple[int, int, int]] = [
            (idx, outf, inf)
            for idx, (inf, outf) in enumerate(
                zip(self.engine.layer_widths[:-1], self.engine.layer_widths[1:], strict=True)
            )
        ]
        if self.engine.use_summary_skip:
            specs.append((-1, 2, self.engine.summary_dim))
            specs.append((-2, 1, self.engine.vov_dim))
        for idx, outf, inf in specs:
            w_mu = np.empty((outf, inf), dtype=np.float32)
            w_rho = np.empty((outf, inf), dtype=np.float32)
            b_mu = np.empty(outf, dtype=np.float32)
            b_rho = np.empty(outf, dtype=np.float32)
            self._lib.npfp_trainer_get_layer_params(
                self.handle,
                idx,
                _f32_ptr(w_mu),
                _f32_ptr(w_rho),
                _f32_ptr(b_mu),
                _f32_ptr(b_rho),
                null_p,
                null_p,
                null_p,
                null_p,
            )
            snap[idx] = (w_mu, w_rho, b_mu, b_rho)
        return snap

    def restore_weights(
        self,
        snap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        sync_engine: bool = True,
    ) -> None:
        """Restore previously captured weights into trainer (and optionally engine)."""
        for idx, (w_mu, w_rho, b_mu, b_rho) in snap.items():
            self._lib.npfp_trainer_set_layer_params(
                self.handle,
                idx,
                _f32_ptr(w_mu),
                _f32_ptr(w_rho),
                _f32_ptr(b_mu),
                _f32_ptr(b_rho),
            )
        if sync_engine:
            self.sync_to_engine()

    def sync_to_pytorch_model(self, model: Any) -> None:
        """Copy trained weights and EB prior_std back into a PyTorch BayesianReturnModel."""
        import torch

        snap = self.snapshot_weights()
        with torch.no_grad():
            for idx, layer in enumerate(model.bnn_layers):
                w_mu, w_rho, b_mu, b_rho = snap[idx]
                layer.weight_mu.copy_(torch.from_numpy(w_mu))
                layer.weight_rho.copy_(torch.from_numpy(w_rho))
                layer.bias_mu.copy_(torch.from_numpy(b_mu))
                layer.bias_rho.copy_(torch.from_numpy(b_rho))
                ps = float(self._lib.npfp_trainer_get_prior_std(self.handle, idx))
                if ps > 0.0:
                    layer.prior_std.fill_(ps)
                    layer._sync_prior_buffers()
                layer._clear_caches()
            if self.engine.use_summary_skip and model.summary_skip is not None:
                for idx, layer in ((-1, model.summary_skip), (-2, model.vov_head)):
                    w_mu, w_rho, b_mu, b_rho = snap[idx]
                    layer.weight_mu.copy_(torch.from_numpy(w_mu))
                    layer.weight_rho.copy_(torch.from_numpy(w_rho))
                    layer.bias_mu.copy_(torch.from_numpy(b_mu))
                    layer.bias_rho.copy_(torch.from_numpy(b_rho))
                    ps = float(self._lib.npfp_trainer_get_prior_std(self.handle, idx))
                    if ps > 0.0:
                        layer.prior_std.fill_(ps)
                        layer._sync_prior_buffers()
                    layer._clear_caches()


__all__ = [
    "NativeAvailabilityError",
    "NativeOutput",
    "NativePfpEngine",
    "NativePfpTrainer",
    "build_native_library",
    "is_native_available",
    "last_load_error",
    "load_native_library",
]
