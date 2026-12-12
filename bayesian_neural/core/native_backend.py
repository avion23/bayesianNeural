"""Native C11 + Apple Accelerate Data-Oriented PFP inference backend."""

from __future__ import annotations

import ctypes
import hashlib
import operator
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
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_void_p = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float

    lib.npfp_engine_create.argtypes = [
        c_i32,  # window_size
        c_i32,  # num_features
        c_i32,  # num_static
        c_i32,  # num_rv_static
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


def _require_f32_c_shape_finite(arr: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    out = _as_f32_c(arr)
    if out.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _validate_out_buffer(arr: np.ndarray, batch: int, name: str) -> None:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray")
    if arr.dtype != _F32_DTYPE:
        raise ValueError(f"{name} must have dtype float32, got {arr.dtype}")
    if arr.shape != (batch,):
        raise ValueError(f"{name} must have shape ({batch},), got {arr.shape}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if not arr.flags.writeable:
        raise ValueError(f"{name} must be writeable")


def _validate_no_output_aliasing(
    batch: int,
    out_mean: np.ndarray,
    out_aleatoric: np.ndarray,
    out_epistemic: np.ndarray,
    out_total: np.ndarray,
) -> None:
    if batch <= 0:
        return
    ptrs = sorted(
        (
            out_mean.ctypes.data,
            out_aleatoric.ctypes.data,
            out_epistemic.ctypes.data,
            out_total.ctypes.data,
        )
    )
    if len(set(ptrs)) != 4 or any(ptrs[i] + batch * 4 > ptrs[i + 1] for i in range(3)):
        raise ValueError("output buffers must not alias or overlap")


class NativePfpEngine:
    """Zero-allocation C11 + Apple Accelerate analytical PFP inference engine."""

    def __init__(
        self,
        *,
        window_size: int = 61,
        num_features: int = 6,
        num_static: int = 0,
        num_rv_static: int | None = None,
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
        if self.num_static < 0:
            raise ValueError("num_static must be non-negative")
        if num_rv_static is None:
            self.num_rv_static = self.num_static
        else:
            if isinstance(num_rv_static, bool):
                raise ValueError("num_rv_static must be an integer or None")
            try:
                rv_count = int(operator.index(num_rv_static))
            except TypeError as exc:
                raise ValueError("num_rv_static must be an integer or None") from exc
            if not 0 <= rv_count <= self.num_static:
                raise ValueError(f"num_rv_static ({rv_count}) must be in [0, {self.num_static}]")
            self.num_rv_static = rv_count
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
            2 * self.num_features + (3 if self.num_rv_static > 0 else 0)
            if self.use_summary_skip
            else 0
        )

        widths_arr = (ctypes.c_int32 * len(self.layer_widths))(*self.layer_widths)
        ptr = self._lib.npfp_engine_create(
            self.window_size,
            self.num_features,
            self.num_static,
            self.num_rv_static,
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
        self._layer_weights: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = [
            None
        ] * self.num_layers
        self._summary_weights: tuple[np.ndarray, ...] | None = None
        self._uncertain_torch_model: Any = None

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._destroy_fn(self._c_void_p(ptr))
            self._ptr = None
            self._handle = ctypes.c_void_p(0)
        if hasattr(self, "_layer_weights"):
            self._layer_weights.clear()
        self._summary_weights = None
        self._uncertain_torch_model = None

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
        layer_i = int(layer_idx)
        if not 0 <= layer_i < len(self.layer_widths) - 1:
            raise ValueError(f"layer_idx {layer_i} out of range [0, {len(self.layer_widths) - 1})")
        in_f = self.layer_widths[layer_i]
        out_f = self.layer_widths[layer_i + 1]
        w_mu_c = _require_f32_c_shape_finite(w_mu, (out_f, in_f), "w_mu")
        w_rho_c = _require_f32_c_shape_finite(w_rho, (out_f, in_f), "w_rho")
        b_mu_c = _require_f32_c_shape_finite(b_mu, (out_f,), "b_mu")
        b_rho_c = _require_f32_c_shape_finite(b_rho, (out_f,), "b_rho")
        self._lib.npfp_engine_set_layer_weights(
            self.handle,
            layer_i,
            _f32_ptr(w_mu_c),
            _f32_ptr(w_rho_c),
            _f32_ptr(b_mu_c),
            _f32_ptr(b_rho_c),
        )
        self._layer_weights[layer_i] = (
            w_mu_c.copy(),
            w_rho_c.copy(),
            b_mu_c.copy(),
            b_rho_c.copy(),
        )
        self._uncertain_torch_model = None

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
        sd = self.summary_dim
        vd = self.vov_dim
        summary_mean_c = _require_f32_c_shape_finite(summary_mean, (sd,), "summary_mean")
        summary_whiten_c = _require_f32_c_shape_finite(summary_whiten, (sd, sd), "summary_whiten")
        skip_w_mu_c = _require_f32_c_shape_finite(skip_w_mu, (2, sd), "skip_w_mu")
        skip_w_rho_c = _require_f32_c_shape_finite(skip_w_rho, (2, sd), "skip_w_rho")
        skip_b_mu_c = _require_f32_c_shape_finite(skip_b_mu, (2,), "skip_b_mu")
        skip_b_rho_c = _require_f32_c_shape_finite(skip_b_rho, (2,), "skip_b_rho")
        vov_w_mu_c = _require_f32_c_shape_finite(vov_w_mu, (1, vd), "vov_w_mu")
        vov_w_rho_c = _require_f32_c_shape_finite(vov_w_rho, (1, vd), "vov_w_rho")
        vov_b_mu_c = _require_f32_c_shape_finite(vov_b_mu, (1,), "vov_b_mu")
        vov_b_rho_c = _require_f32_c_shape_finite(vov_b_rho, (1,), "vov_b_rho")
        self._lib.npfp_engine_set_summary_weights(
            self.handle,
            _f32_ptr(summary_mean_c),
            _f32_ptr(summary_whiten_c),
            _f32_ptr(skip_w_mu_c),
            _f32_ptr(skip_w_rho_c),
            _f32_ptr(skip_b_mu_c),
            _f32_ptr(skip_b_rho_c),
            _f32_ptr(vov_w_mu_c),
            _f32_ptr(vov_w_rho_c),
            _f32_ptr(vov_b_mu_c),
            _f32_ptr(vov_b_rho_c),
        )
        self._summary_weights = (
            summary_mean_c.copy(),
            summary_whiten_c.copy(),
            skip_w_mu_c.copy(),
            skip_w_rho_c.copy(),
            skip_b_mu_c.copy(),
            skip_b_rho_c.copy(),
            vov_w_mu_c.copy(),
            vov_w_rho_c.copy(),
            vov_b_mu_c.copy(),
            vov_b_rho_c.copy(),
        )
        self._uncertain_torch_model = None

    def finalize_weights(self) -> None:
        self._lib.npfp_engine_finalize_weights(self.handle)

    @classmethod
    def from_pytorch_model(cls, model: Any, *, initial_batch_cap: int = 256) -> NativePfpEngine:
        """Create and pack a NativePfpEngine from a PyTorch BayesianReturnModel."""
        num_static = int(getattr(model, "num_static_features", 0))
        raw_rv = getattr(model, "num_rv_static_features", None)
        num_rv_static = num_static if raw_rv is None else int(raw_rv)
        engine = cls(
            window_size=int(model.window_size),
            num_features=int(model.num_features),
            num_static=num_static,
            num_rv_static=num_rv_static,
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

    def _validate_raw_inputs(
        self,
        window_inputs: Any,
        static_inputs: Any,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        win = _as_f32_c(window_inputs)
        if win.ndim != 3 or win.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(
                f"expected window_inputs [B, {self.window_size}, {self.num_features}], got {win.shape}"
            )
        batch = int(win.shape[0])
        stat: np.ndarray | None = None
        if self.num_static > 0:
            if static_inputs is None:
                raise ValueError(f"static_inputs required (num_static={self.num_static})")
            stat = _as_f32_c(static_inputs)
            if stat.ndim != 2 or stat.shape != (batch, self.num_static):
                raise ValueError(
                    f"expected static_inputs [{batch}, {self.num_static}], got {stat.shape}"
                )
        elif static_inputs is not None:
            stat_chk = _as_f32_c(static_inputs)
            if stat_chk.ndim != 2 or stat_chk.shape != (batch, 0):
                raise ValueError(
                    f"expected empty static_inputs ({batch}, 0) when num_static=0, got {stat_chk.shape}"
                )
        return win, stat

    def _validate_input_variances(
        self,
        win_shape: tuple[int, ...],
        batch: int,
        window_variance: Any,
        static_variance: Any,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        wvar: np.ndarray | None = None
        if window_variance is not None:
            wvar = _as_f32_c(window_variance)
            if wvar.shape != win_shape:
                raise ValueError(f"expected window_variance {win_shape}, got {wvar.shape}")
            if not (np.isfinite(wvar).all() and np.all(wvar >= 0.0)):
                raise ValueError("window_variance must be finite and non-negative")

        svar: np.ndarray | None = None
        if static_variance is not None:
            svar_chk = _as_f32_c(static_variance)
            if self.num_static == 0:
                if svar_chk.ndim != 2 or svar_chk.shape != (batch, 0):
                    raise ValueError(
                        f"expected empty static_variance ({batch}, 0) when num_static=0, got {svar_chk.shape}"
                    )
            else:
                if svar_chk.ndim != 2 or svar_chk.shape != (batch, self.num_static):
                    raise ValueError(
                        f"expected static_variance [{batch}, {self.num_static}], got {svar_chk.shape}"
                    )
                if not (np.isfinite(svar_chk).all() and np.all(svar_chk >= 0.0)):
                    raise ValueError("static_variance must be finite and non-negative")
                svar = svar_chk
        return wvar, svar

    def _ensure_uncertain_torch_model(self) -> Any:
        """Lazily mirror weights into a CPU BayesianReturnModel for composite-Jacobian uncertain inference."""
        if self._uncertain_torch_model is not None:
            return self._uncertain_torch_model
        if any(layer is None for layer in self._layer_weights):
            raise RuntimeError("NativePfpEngine layer weights have not been initialized")
        if self.use_summary_skip and self._summary_weights is None:
            raise RuntimeError("NativePfpEngine summary weights have not been initialized")

        import torch

        from .model import BayesianReturnModel

        model = BayesianReturnModel(
            window_size=self.window_size,
            num_features=self.num_features,
            num_static_features=self.num_static,
            num_rv_static_features=self.num_rv_static,
            hidden_sizes=self.hidden_sizes,
            use_summary_skip=self.use_summary_skip,
            std_floor=self.std_floor,
            variance_floor=self.variance_floor,
            stein_alpha=self.stein_alpha,
            input_leak=self.input_leak,
        )
        with torch.no_grad():
            for layer, packed in zip(model.bnn_layers, self._layer_weights, strict=True):
                assert packed is not None
                w_mu, w_rho, b_mu, b_rho = packed
                layer.weight_mu.copy_(torch.from_numpy(w_mu))  # type: ignore[operator]
                layer.weight_rho.copy_(torch.from_numpy(w_rho))  # type: ignore[operator]
                layer.bias_mu.copy_(torch.from_numpy(b_mu))  # type: ignore[operator]
                layer.bias_rho.copy_(torch.from_numpy(b_rho))  # type: ignore[operator]
            if self.use_summary_skip and self._summary_weights is not None:
                (
                    s_mean,
                    s_whiten,
                    skip_w_mu,
                    skip_w_rho,
                    skip_b_mu,
                    skip_b_rho,
                    vov_w_mu,
                    vov_w_rho,
                    vov_b_mu,
                    vov_b_rho,
                ) = self._summary_weights
                assert model.summary_skip is not None and model.vov_head is not None
                model.summary_mean.copy_(torch.from_numpy(s_mean))
                model.summary_whiten.copy_(torch.from_numpy(s_whiten))
                model.summary_skip.weight_mu.copy_(torch.from_numpy(skip_w_mu))
                model.summary_skip.weight_rho.copy_(torch.from_numpy(skip_w_rho))
                model.summary_skip.bias_mu.copy_(torch.from_numpy(skip_b_mu))
                model.summary_skip.bias_rho.copy_(torch.from_numpy(skip_b_rho))
                model.vov_head.weight_mu.copy_(torch.from_numpy(vov_w_mu))
                model.vov_head.weight_rho.copy_(torch.from_numpy(vov_w_rho))
                model.vov_head.bias_mu.copy_(torch.from_numpy(vov_b_mu))
                model.vov_head.bias_rho.copy_(torch.from_numpy(vov_b_rho))
        model.eval()
        self._uncertain_torch_model = model
        return model

    def _predict_uncertain_into(
        self,
        win: np.ndarray,
        stat: np.ndarray | None,
        wvar: np.ndarray | None,
        svar: np.ndarray | None,
        *,
        out_mean: np.ndarray,
        out_aleatoric: np.ndarray,
        out_epistemic: np.ndarray,
        out_total: np.ndarray,
    ) -> None:
        """Compute uncertain-input moments via exact composite Jacobian + bounded leak parity.

        The C11 arena only propagates independent per-coordinate variances, so
        uncertain-input calls route through the PyTorch composite-Jacobian path
        to cancel shared raw-input dependencies across trunk, summary_skip, and vov_head.
        """
        import torch

        def _to_tensor(arr: np.ndarray | None) -> torch.Tensor | None:
            if arr is None:
                return None
            return torch.from_numpy(arr if arr.flags.writeable else arr.copy())

        model = self._ensure_uncertain_torch_model()
        out = model.predict(
            _to_tensor(win),
            static_inputs=_to_tensor(stat),
            input_variance=_to_tensor(wvar),
            static_variance=_to_tensor(svar),
        )
        np.copyto(out_mean, out.mean.numpy())
        np.copyto(out_aleatoric, out.aleatoric_variance.numpy())
        np.copyto(out_epistemic, out.epistemic_variance.numpy())
        np.copyto(out_total, out.total_variance.numpy())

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
        """Zero-allocation deterministic forward pass into caller-owned arrays.

        When ``window_variance`` or ``static_variance`` is provided, routes through
        the composite-Jacobian parity path so shared raw-input covariances across
        trunk, ``summary_skip``, and ``vov_head`` and bounded ``input_leak``
        derivatives match ``BayesianReturnModel``.
        """
        if not self._ptr:
            raise RuntimeError("NativePfpEngine has been closed")
        win, stat = self._validate_raw_inputs(window_inputs, static_inputs)
        batch = int(win.shape[0])
        wvar, svar = self._validate_input_variances(
            win.shape, batch, window_variance, static_variance
        )
        _validate_out_buffer(out_mean, batch, "out_mean")
        _validate_out_buffer(out_aleatoric, batch, "out_aleatoric")
        _validate_out_buffer(out_epistemic, batch, "out_epistemic")
        _validate_out_buffer(out_total, batch, "out_total")
        _validate_no_output_aliasing(batch, out_mean, out_aleatoric, out_epistemic, out_total)

        if wvar is not None or svar is not None:
            self._predict_uncertain_into(
                win,
                stat,
                wvar,
                svar,
                out_mean=out_mean,
                out_aleatoric=out_aleatoric,
                out_epistemic=out_epistemic,
                out_total=out_total,
            )
            return

        rc = self._fn_forward(
            self._handle,
            batch,
            _f32_ptr(win),
            _f32_ptr(stat),
            _f32_ptr(wvar),
            _f32_ptr(svar),
            _f32_ptr(out_mean),
            _f32_ptr(out_aleatoric),
            _f32_ptr(out_epistemic),
            _f32_ptr(out_total),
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
        win, stat = self._validate_raw_inputs(window_inputs, static_inputs)
        batch = int(win.shape[0])
        wvar, svar = self._validate_input_variances(
            win.shape, batch, window_variance, static_variance
        )
        out_mean = np.empty(batch, dtype=np.float32)
        out_ale = np.empty(batch, dtype=np.float32)
        out_epi = np.empty(batch, dtype=np.float32)
        out_tot = np.empty(batch, dtype=np.float32)
        self.predict_into(
            win,
            stat,
            out_mean=out_mean,
            out_aleatoric=out_ale,
            out_epistemic=out_epi,
            out_total=out_tot,
            window_variance=wvar,
            static_variance=svar,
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
        sx: np.ndarray | None = None
        if summary_x is not None:
            sx_chk = _as_f32_c(summary_x)
            if not self.use_summary_skip:
                if sx_chk.ndim != 2 or sx_chk.shape != (batch, 0):
                    raise ValueError(
                        f"expected empty summary_x ({batch}, 0) when use_summary_skip=False, got {sx_chk.shape}"
                    )
            else:
                if sx_chk.ndim != 2 or sx_chk.shape != (batch, self.summary_dim):
                    raise ValueError(
                        f"expected summary_x [{batch}, {self.summary_dim}], got {sx_chk.shape}"
                    )
                sx = sx_chk
        vx: np.ndarray | None = None
        if vov_x is not None:
            vx_chk = _as_f32_c(vov_x)
            if not self.use_summary_skip:
                if vx_chk.ndim != 2 or vx_chk.shape != (batch, 0):
                    raise ValueError(
                        f"expected empty vov_x ({batch}, 0) when use_summary_skip=False, got {vx_chk.shape}"
                    )
            else:
                if vx_chk.ndim != 2 or vx_chk.shape != (batch, self.vov_dim):
                    raise ValueError(
                        f"expected vov_x [{batch}, {self.vov_dim}], got {vx_chk.shape}"
                    )
                vx = vx_chk
        _validate_out_buffer(out_mean, batch, "out_mean")
        _validate_out_buffer(out_aleatoric, batch, "out_aleatoric")
        _validate_out_buffer(out_epistemic, batch, "out_epistemic")
        _validate_out_buffer(out_total, batch, "out_total")
        _validate_no_output_aliasing(batch, out_mean, out_aleatoric, out_epistemic, out_total)

        rc = self._fn_forward_precomputed(
            self._handle,
            batch,
            _f32_ptr(fb),
            _f32_ptr(sx),
            _f32_ptr(vx),
            _f32_ptr(out_mean),
            _f32_ptr(out_aleatoric),
            _f32_ptr(out_epistemic),
            _f32_ptr(out_total),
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
        if fb.ndim != 2 or fb.shape[1] != self.in_width:
            raise ValueError(f"expected flat_bounded [B, {self.in_width}], got {fb.shape}")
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
        if not self._ptr:
            raise RuntimeError("NativePfpEngine has been closed")
        win, stat = self._validate_raw_inputs(window_inputs, static_inputs)
        batch = int(win.shape[0])
        flat_b = np.empty((batch, self.in_width), dtype=np.float32)
        sum_x = (
            np.empty((batch, self.summary_dim), dtype=np.float32) if self.use_summary_skip else None
        )
        vov_x = np.empty((batch, self.vov_dim), dtype=np.float32) if self.use_summary_skip else None
        rc = self._fn_precompute(
            self._handle,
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


__all__ = [
    "NativeAvailabilityError",
    "NativeOutput",
    "NativePfpEngine",
    "build_native_library",
    "is_native_available",
    "last_load_error",
    "load_native_library",
]
