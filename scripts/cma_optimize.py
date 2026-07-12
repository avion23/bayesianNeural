#!/usr/bin/env python3
"""
CMA-ES optimization for BNN hyperparameters.
Walk-forward CV, rejection gates, fold variance penalty, coverage penalty,
multiprocessing, resume, held-out test split, uncertainty quality.
"""

import os

# Prevent cma/BLAS from corrupting PyTorch's BLAS state on macOS ARM.
# Must be set before any BLAS-linked library is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import sys
import time
import json
import math
import pickle
import tempfile
import shutil
import hashlib
import cProfile
import io
import pstats
import weakref
import gc
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager

import numpy as np
import torch
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_default_config, validate_config, merge_configs
from src.training.config import return_horizon_kwargs
from src.training.core import score_metrics
from src.cli_types import optional_positive_int
from src.preprocessing import BitcoinPreprocessor
from src.batch_loader import IndexedWindowBatchLoader, TensorBatchLoader
from src.market_data import (
    canonicalize_market_data,
    contiguous_target_mask,
    read_parquet_market_data,
)

# Walk-forward CV
N_FOLDS = 3
FOLD_STD_PENALTY = 0.3

# Rejection gates -- configs worse than these are hard-rejected
DIR_ACC_REJECT = 0.45
VAL_LOSS_REJECT = 10.0
FITNESS_WORST = -10.0

CMA_FAILURE_PENALTY = 1e6

# Coverage penalty in fitness (deviation from Gaussian expectation)
COVERAGE_TARGET_1SIGMA = 0.6827  # erf(1/sqrt(2))
COVERAGE_TARGET_2SIGMA = 0.9545  # erf(2/sqrt(2))
COVERAGE_PENALTY_1SIGMA = 0.5
COVERAGE_PENALTY_2SIGMA = 0.25

# ---------------------------------------------------------------------------
# Module-level multiprocessing state
# ---------------------------------------------------------------------------
_WORKER_PRELOADED_DATA = None
_WORKER_N_FOLDS = None
_WORKER_FOLD_CACHE = OrderedDict()
_THREADPOOL_LIMITER = None
FOLD_CACHE_SIZE = 1
# One-million-row end-to-end measurements on the target Apple Silicon host
# saturated at four processes (6.85s versus 7.27s at twelve). Explicit worker
# counts remain available for different machines and longer candidates.
MAX_AUTO_WORKERS = 4
FULL_HISTORY_AUTO_WORKERS = 12
FULL_HISTORY_MIN_ROWS = 3_000_000
FULL_HISTORY_MIN_MEMORY_BYTES = 48 * 1024**3
AUTO_PARALLEL_WORK_UNITS = 1_000_000
AUTO_MEMORY_FRACTION = 0.70
AUTO_WORKER_BASE_BYTES = 768 * 1024**2
AUTO_WORKER_BYTES_PER_ROW = 768


def _physical_memory_bytes():
    """Return installed RAM without adding swap to the candidate budget."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _resolve_worker_count(
    requested, population, cpu_count=None, *, max_rows=None,
    candidate_epochs=None, n_folds=None, total_memory_bytes=None,
):
    """Resolve candidate processes without oversubscribing numerical kernels."""
    population = int(population)
    if population < 1:
        raise ValueError("population must be positive")
    if requested not in (None, "auto", 0, "0"):
        workers = int(requested)
        if workers < 1:
            raise ValueError("n_workers must be positive or 'auto'")
        return min(workers, population)
    if max_rows is not None and candidate_epochs is not None and n_folds is not None:
        work_units = int(max_rows) * int(candidate_epochs) * int(n_folds)
        if work_units < AUTO_PARALLEL_WORK_UNITS:
            return 1
    available = int(cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    cpu_budget = max(1, available - 2)
    memory = total_memory_bytes if total_memory_bytes is not None else _physical_memory_bytes()
    auto_cap = MAX_AUTO_WORKERS
    if (
        max_rows is not None
        and int(max_rows) >= FULL_HISTORY_MIN_ROWS
        and memory is not None
        and int(memory) >= FULL_HISTORY_MIN_MEMORY_BYTES
    ):
        # Full-history production measurements scale through twelve workers.
        # Require a large-memory host explicitly: smaller/unknown hosts retain
        # the conservative cap and row-based memory budget below.
        auto_cap = FULL_HISTORY_AUTO_WORKERS
    memory_budget = auto_cap
    if memory and max_rows is not None:
        if auto_cap == MAX_AUTO_WORKERS:
            per_worker = AUTO_WORKER_BASE_BYTES + int(max_rows) * AUTO_WORKER_BYTES_PER_ROW
            memory_budget = max(1, int(int(memory) * AUTO_MEMORY_FRACTION // per_worker))
    return max(1, min(population, auto_cap, cpu_budget, memory_budget))


def _set_worker_preloaded_data(data, n_folds, reset_cache=False):
    global _WORKER_PRELOADED_DATA, _WORKER_N_FOLDS, _WORKER_FOLD_CACHE
    if reset_cache or data is not _WORKER_PRELOADED_DATA:
        _WORKER_FOLD_CACHE = OrderedDict()
    _WORKER_PRELOADED_DATA = data
    _WORKER_N_FOLDS = n_folds


def _get_worker_preloaded_data():
    return _WORKER_PRELOADED_DATA, _WORKER_N_FOLDS


def _stage_worker_data(preloaded_data, directory):
    """Write immutable frames once for memory-mapped access by spawned workers."""
    os.makedirs(directory, exist_ok=False)
    assets = []
    try:
        for index, (name, frame) in enumerate(preloaded_data.items()):
            path = os.path.join(directory, f"asset_{index}.arrow")
            frame.write_ipc(path, compression="uncompressed")
            assets.append((name, path))
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return {"format": "polars_ipc_v1", "assets": tuple(assets)}


def _open_worker_data(data_or_descriptor):
    """Open staged Arrow data without copying its column buffers into each worker."""
    if not (
        isinstance(data_or_descriptor, dict)
        and data_or_descriptor.get("format") == "polars_ipc_v1"
    ):
        return data_or_descriptor
    return OrderedDict(
        (name, pl.read_ipc(path, memory_map=True))
        for name, path in data_or_descriptor["assets"]
    )


def _configure_worker_threads():
    """Use one numerical thread per candidate process to avoid oversubscription."""
    global _THREADPOOL_LIMITER
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch only permits setting inter-op threads before parallel work.
        pass
    try:
        from threadpoolctl import threadpool_limits
        _THREADPOOL_LIMITER = threadpool_limits(limits=1)
    except ImportError:
        # Environment variables still constrain libraries loaded by workers.
        _THREADPOOL_LIMITER = None


def _release_process_memory():
    """Return freed large fold buffers to the OS between streamed folds."""
    gc.collect()
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.malloc_zone_pressure_relief(None, 0)
    except (AttributeError, OSError):
        pass


def _worker_init(preloaded_data, n_folds):
    """Initialize a worker from direct data or a memory-mapped Arrow descriptor."""
    _configure_worker_threads()
    _set_worker_preloaded_data(
        _open_worker_data(preloaded_data), n_folds, reset_cache=True,
    )


# ---------------------------------------------------------------------------
# Utility helpers (module-level for pickling / multiprocessing)
# ---------------------------------------------------------------------------

def _finite_float(value, default):
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, deque):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _paired_block_ci(differences, block_size, reps=500, seed=2304):
    """Deterministic circular moving-block bootstrap CI for paired differences."""
    values = np.asarray(differences, dtype=np.float64)
    if values.size == 0:
        return {"mean": None, "ci95": [None, None], "block_size": block_size}
    if not np.isfinite(values).all():
        raise ValueError("paired differences must be finite")
    block_size = max(1, min(int(block_size), len(values)))
    rng = np.random.default_rng(seed)
    draws = np.empty(reps, dtype=np.float64)
    offsets = np.arange(block_size)
    n_blocks = math.ceil(len(values) / block_size)
    for rep in range(reps):
        starts = rng.integers(0, len(values), n_blocks)
        indices = (starts[:, None] + offsets[None, :]).reshape(-1)[:len(values)]
        draws[rep] = values[indices % len(values)].mean()
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "block_size": int(block_size), "reps": int(reps), "seed": int(seed),
    }


def _metrics_rejected_standalone(metrics, target_mode):
    """Module-level metric rejection gate."""
    vl = metrics.get("val_loss", float("inf"))
    nr = metrics.get("strategy_net_return", float("nan"))
    posterior_std = metrics.get("avg_posterior_std")

    if not math.isfinite(vl) or vl > VAL_LOSS_REJECT:
        return True, f"val_loss={vl:.4g}"
    if not math.isfinite(nr):
        return True, f"net_return={nr}"
    if posterior_std is not None and not math.isfinite(float(posterior_std)):
        return True, f"avg_posterior_std={posterior_std}"
    if target_mode == "forward_return":
        coverage = metrics.get("trade_coverage", 0.0)
        active_count = metrics.get("active_trade_count", 0)
        active_dir = metrics.get("active_directional_accuracy", 0.0)
        if active_count <= 0 or coverage <= 0.0:
            return True, "no_active_trades"
        if active_dir < DIR_ACC_REJECT and nr <= 0.0:
            return True, f"active_dir={active_dir:.4f}, net_return={nr:.6g}"
        return False, ""

    da = metrics.get("directional_accuracy", 0.0)
    if not math.isfinite(da) or da < DIR_ACC_REJECT:
        return True, f"dir_acc={da:.4f}"
    return False, ""


# ---------------------------------------------------------------------------
# Atomic write helper
# ---------------------------------------------------------------------------

def _atomic_json_write(data, filepath, indent=2):
    """Write JSON atomically via tempfile + os.replace."""
    directory = os.path.dirname(filepath)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(data, f, indent=indent)
        os.replace(tmp_path, filepath)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _objective_trace_hash(trace):
    """Hash objective inputs/outputs while excluding nondeterministic timings."""
    canonical = [
        {
            "candidate": item["candidate"],
            "cost": item["cost"],
            "rejected": item["rejected"],
            "reason": item["reason"],
        }
        for item in trace
    ]
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _profile_summary(profiler, limit=30):
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative")
    stats.print_stats(limit)
    return stream.getvalue()


def _evaluation_loaders(train_tensors, val_tensors, batch_size):
    """Build zero-copy loaders for tensors already resident in memory."""
    return (
        TensorBatchLoader(
            train_tensors[0], train_tensors[1],
            batch_size=batch_size, shuffle=True, dataloader_rng=True,
        ),
        TensorBatchLoader(
            val_tensors[0], val_tensors[1],
            batch_size=batch_size, shuffle=False,
        ),
    )


@contextmanager
def _preserve_parent_rng_state():
    """Prevent in-process candidate seeding from perturbing CMA's RNG stream."""
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


# ---------------------------------------------------------------------------
# Module-level fold building (for multiprocessing workers)
# ---------------------------------------------------------------------------

class _Reshape3DLoader:
    """Wraps a TensorBatchLoader, reshaping 2D (N, W*F) back to 3D (N, W, F)."""

    def __init__(self, loader, window_size, num_features):
        self._loader = loader
        self._ws = window_size
        self._nf = num_features
        self.dataset = loader.dataset

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        for tensors in self._loader:
            x, y = tensors[0], tensors[1]
            yield x.reshape(-1, self._ws, self._nf), y


def _make_fold_from_slices_standalone(
    config, train_start, train_end, val_start, val_end, preloaded_data,
):
    """Build one fold from temporal slices of preloaded DataFrames."""
    from src.data_preparation import evaluation_stride, window_start_indices

    train_sources, val_sources = [], []
    all_val_target_medians, all_val_target_iqrs = [], []
    asset_stats = {}

    for asset_name, df in preloaded_data.items():
        n = len(df)
        te = min(train_end, n)
        vs = min(val_start, n)
        ve = min(val_end, n)
        if te <= train_start or ve <= vs:
            continue

        train_df = df.slice(train_start, te - train_start)
        val_df = df.slice(vs, ve - vs)

        if len(train_df) == 0 or len(val_df) == 0:
            continue

        preprocessor = BitcoinPreprocessor(
            gamma=config["gamma"],
            horizon=config["horizon"],
            target_mode=config.get("target_mode", "forward_return"),
            target_price_col=config.get("target_price_col", "close"),
        )
        train_result = preprocessor.fit_preprocess_for_training(
            train_df, config["window_size"]
        )

        asset_stats[asset_name] = {
            "input_stats": preprocessor.input_stats,
            "target_stats": preprocessor.target_stats,
            "return_clip_bounds": preprocessor._return_clip_bounds,
        }

        train_x, train_y = train_result
        val_x, val_y = preprocessor.preprocess_for_training(
            val_df, config["window_size"], fit_stats=False
        )

        if len(train_x) > 0:
            mask = contiguous_target_mask(
                train_df, lookback=config["window_size"],
                horizon=config["horizon"], target_count=len(train_y),
            )
            starts = window_start_indices(
                train_x, train_y, config["window_size"], stride=8, mask=mask
            )
            if len(starts) > 0:
                train_sources.append((train_x, train_y, starts))

        if len(val_x) > 0:
            mask = contiguous_target_mask(
                val_df, lookback=config["window_size"],
                horizon=config["horizon"], target_count=len(val_y),
            )
            starts = window_start_indices(
                val_x, val_y, config["window_size"],
                stride=evaluation_stride(config["window_size"], config["horizon"]),
                mask=mask,
            )
            if len(starts) > 0:
                val_sources.append((val_x, val_y, starts))
                target_median, target_iqr = preprocessor.target_stats
                all_val_target_medians.append(
                    np.full(len(starts), target_median, dtype=np.float32)
                )
                all_val_target_iqrs.append(
                    np.full(len(starts), target_iqr, dtype=np.float32)
                )

    if not train_sources or not val_sources:
        return None

    def combine(items):
        return items[0] if len(items) == 1 else np.concatenate(items, axis=0)

    val_target_medians = combine(all_val_target_medians)
    val_target_iqrs = combine(all_val_target_iqrs)

    asset_stats["_val_target_medians"] = torch.from_numpy(val_target_medians).float()
    asset_stats["_val_target_iqrs"] = torch.from_numpy(val_target_iqrs).float()

    asset_stats["_window_shape"] = (config["window_size"], train_sources[0][0].shape[1])

    bs = config["batch_size"]
    train_loader = IndexedWindowBatchLoader(
        train_sources, window_size=config["window_size"], batch_size=bs, shuffle=True,
    )
    val_loader = IndexedWindowBatchLoader(
        val_sources, window_size=config["window_size"], batch_size=bs, shuffle=False,
    )

    return train_loader, val_loader, asset_stats


def _fold_cache_key(config, preloaded_data, n_folds):
    """Return every input that determines prepared fold tensors and loaders."""
    target_mode = config.get("target_mode", "forward_return")
    data_key = tuple(
        (name, id(df), len(df) if hasattr(df, "__len__") else None)
        for name, df in preloaded_data.items()
    )
    return (
        int(n_folds), data_key, target_mode,
        config.get("target_price_col", "close"),
        int(config["window_size"]), int(config["horizon"]),
        float(config.get("gamma", 1.0)) if target_mode == "delayed_reward" else None,
        int(config["batch_size"]),
        bool(config.get("use_enhanced_features", False)),
    )


def clear_fold_cache():
    """Release the process-local prepared-fold LRU cache."""
    global _WORKER_FOLD_CACHE
    _WORKER_FOLD_CACHE = OrderedDict()


def _cached_folds(key, preloaded_data):
    entry = _WORKER_FOLD_CACHE.get(key)
    if entry is None:
        return None
    references, folds = entry
    current = tuple(preloaded_data.items())
    if len(references) != len(current) or any(
        cached_name != name or reference() is not frame
        for (cached_name, reference), (name, frame) in zip(references, current)
    ):
        _WORKER_FOLD_CACHE.pop(key, None)
        return None
    _WORKER_FOLD_CACHE.move_to_end(key)
    return folds


def _cache_folds(key, preloaded_data, folds):
    def identity_reference(frame):
        try:
            return weakref.ref(frame)
        except TypeError:
            return lambda: frame

    references = tuple(
        (name, identity_reference(frame)) for name, frame in preloaded_data.items()
    )
    _WORKER_FOLD_CACHE[key] = (references, folds)
    _WORKER_FOLD_CACHE.move_to_end(key)
    while len(_WORKER_FOLD_CACHE) > FOLD_CACHE_SIZE:
        _WORKER_FOLD_CACHE.popitem(last=False)
    return folds


def _build_wf_folds_standalone(config, preloaded_data, n_folds, *, use_cache=True):
    """Build walk-forward CV folds from preloaded data."""
    global _WORKER_FOLD_CACHE
    cache_key = _fold_cache_key(config, preloaded_data, n_folds)
    if use_cache:
        cached = _cached_folds(cache_key, preloaded_data)
        if cached is not None:
            return cached
    gap = config["horizon"] + config["window_size"] + 100
    min_len = min(len(df) for df in preloaded_data.values())

    n_blocks = n_folds + 2
    block = max(1, min_len // n_blocks)

    folds = []
    for i in range(n_folds):
        train_end = block * (i + 1)
        val_start = train_end + gap
        val_end = min(train_end + block, min_len)
        if val_start >= val_end:
            continue
        fold = _make_fold_from_slices_standalone(
            config, 0, train_end, val_start, val_end, preloaded_data,
        )
        if fold is not None:
            folds.append(fold)

    if use_cache:
        _cache_folds(cache_key, preloaded_data, folds)
    return folds


def _iter_wf_folds_standalone(config, preloaded_data, n_folds):
    """Yield prepared folds one at a time to bound peak window-tensor memory."""
    gap = config["horizon"] + config["window_size"] + 100
    min_len = min(len(df) for df in preloaded_data.values())
    block = max(1, min_len // (n_folds + 2))
    for i in range(n_folds):
        train_end = block * (i + 1)
        val_start = train_end + gap
        val_end = min(train_end + block, min_len)
        if val_start >= val_end:
            continue
        fold = _make_fold_from_slices_standalone(
            config, 0, train_end, val_start, val_end, preloaded_data,
        )
        if fold is not None:
            try:
                yield fold
            finally:
                # A suspended generator otherwise retains its last yielded
                # fold while the next one is materialized.
                del fold
                _release_process_memory()


def _get_or_build_worker_folds(config, preloaded_data, n_folds):
    """Reuse immutable prepared folds for candidates with identical data shape."""
    key = _fold_cache_key(config, preloaded_data, n_folds)
    cached = _cached_folds(key, preloaded_data)
    if cached is not None:
        return cached, True
    folds = _build_wf_folds_standalone(config, preloaded_data, n_folds)
    # A monkeypatched or alternative builder may not populate the shared cache.
    # Centralize LRU policy here rather than duplicating its implementation.
    if _cached_folds(key, preloaded_data) is not folds:
        _cache_folds(key, preloaded_data, folds)
    return folds, False


# ---------------------------------------------------------------------------
# Module-level training function (for multiprocessing)
# ---------------------------------------------------------------------------

def _train_on_fold_standalone(config, train_loader, val_loader, asset_stats, device_str, scaler, seed,
                              return_timing=False):
    """Train on one fold. Returns (metrics_dict, model)."""
    from src.models import BNN
    from src.training.core import _batch_train_step, evaluate_model
    from src.utils import beta_schedule

    # Fold preparation and cache hits can consume different amounts of global
    # RNG state. Candidate initialization must depend only on its explicit seed.
    candidate_seed = int(seed)
    np.random.seed(candidate_seed)
    torch.manual_seed(candidate_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(candidate_seed)

    device_obj = torch.device(device_str)
    num_features = int(asset_stats["_window_shape"][1])
    phase_started = time.perf_counter()
    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[
            config["hidden_size"],
            config["hidden_size"] // 2,
            (2 if config["likelihood"] == "gaussian" else 1),
        ],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=num_features,
        activation=config.get("activation", "leaky_relu"),
        rho_init=config.get("rho_init", -3.0),
        **return_horizon_kwargs(config),
        student_t_df=config.get("student_t_df", 3.0),
        predict_mu=config.get("predict_mu", True),
    ).to(device_obj)

    model_init_seconds = time.perf_counter() - phase_started
    mu_params = [p for n, p in model.named_parameters() if "mu" in n]
    rho_params = [p for n, p in model.named_parameters() if "rho" in n]
    other_params = [
        p
        for n, p in model.named_parameters()
        if "mu" not in n and "rho" not in n
    ]
    phase_started = time.perf_counter()
    optimizer = torch.optim.AdamW(
        [
            {"params": mu_params, "weight_decay": 0.0},
            {"params": rho_params, "weight_decay": 0.0},
            {"params": other_params, "weight_decay": 1e-5},
        ],
        lr=config["learning_rate"],
    )
    adam_cold_init_seconds = time.perf_counter() - phase_started
    training_seconds = 0.0
    validation_seconds = 0.0
    adam_warm_init_seconds = 0.0
    first_step = True

    best_fitness = -float("inf")
    best_val_metrics = None
    best_train_loss = None
    best_state = None
    plateau_counter = 0
    last_vm = None

    ws = config["window_size"]
    nf = int(asset_stats["_window_shape"][1])
    val_loader_3d = _Reshape3DLoader(val_loader, ws, nf)
    eval_interval = config.get("eval_interval", 1)

    for epoch in range(config["epochs"]):
        model.train()

        beta_warmup_epochs = config.get("beta_warmup_epochs", 2)
        warmup_ratio = (
            beta_warmup_epochs / config["epochs"]
            if config["epochs"] > 0
            else 0.0
        )

        beta = beta_schedule(
            epoch + 1,
            config["epochs"],
            len(train_loader.dataset),
            by="epoch",
            schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio,
            max_beta=config.get("max_beta", 1.0),
        )

        epoch_train_losses = []
        for x_price, target in train_loader:
            x_price = x_price.reshape(-1, ws, nf).to(device_obj)
            target = target.to(device_obj)
            step_started = time.perf_counter()
            loss_tensor = _batch_train_step(
                model,
                optimizer,
                x_price,
                target,
                len(train_loader.dataset),
                beta,
                scaler=scaler,
                config=config,
            )
            step_seconds = time.perf_counter() - step_started
            if first_step:
                adam_warm_init_seconds = step_seconds
                first_step = False
            else:
                training_seconds += step_seconds
            epoch_train_losses.append(loss_tensor)

        is_last = epoch == config["epochs"] - 1
        should_eval = (epoch % eval_interval == 0) or is_last

        if should_eval:
            validation_started = time.perf_counter()
            val_metrics = evaluate_model(
                model, val_loader_3d, device_str, asset_stats, config
            )
            validation_seconds += time.perf_counter() - validation_started
            last_vm = val_metrics
        else:
            val_metrics = last_vm

        if val_metrics is not None:
            current_fitness = score_metrics(val_metrics, config.get("target_mode"))
            if current_fitness > best_fitness:
                best_fitness = current_fitness
                best_val_metrics = val_metrics.copy()
                best_train_loss = (
                    torch.stack(epoch_train_losses).mean().item()
                    if epoch_train_losses
                    else 0.0
                )
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                plateau_counter = 0
            else:
                plateau_counter += 1

        patience = config.get("patience", 30)
        if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_val_metrics = (
        best_val_metrics if best_val_metrics is not None else last_vm
    )
    metrics = {
        "train_loss": (
            best_train_loss
            if best_train_loss is not None
            else (
                torch.stack(epoch_train_losses).mean().item()
                if epoch_train_losses
                else 0.0
            )
        ),
        "val_loss": final_val_metrics["val_loss"],
        "main_correlation": final_val_metrics["main_correlation"],
        "combined_fitness": best_fitness,
        "kl_divergence": model.kl_divergence().item(),
        "directional_accuracy": final_val_metrics.get(
            "directional_accuracy", 0.0
        ),
        "long_short_edge": final_val_metrics.get("long_short_edge", 0.0),
        "strategy_gross_return": final_val_metrics.get(
            "strategy_gross_return", 0.0
        ),
        "strategy_fee_return": final_val_metrics.get(
            "strategy_fee_return", 0.0
        ),
        "strategy_net_return": final_val_metrics.get(
            "strategy_net_return", 0.0
        ),
        "strategy_turnover": final_val_metrics.get("strategy_turnover", 0.0),
        "trade_coverage": final_val_metrics.get("trade_coverage", 0.0),
        "strategy_threshold": final_val_metrics.get("strategy_threshold", 0.0),
        "active_directional_accuracy": final_val_metrics.get(
            "active_directional_accuracy", 0.0
        ),
        "active_trade_count": final_val_metrics.get("active_trade_count", 0),
        "threshold_sweep": final_val_metrics.get("threshold_sweep", []),
        "avg_posterior_std": model.posterior_width_diagnostics(),
    }

    if return_timing:
        return metrics, model, {
            "model_init_seconds": model_init_seconds,
            "adam_cold_init_seconds": adam_cold_init_seconds,
            "adam_warm_init_seconds": adam_warm_init_seconds,
            "training_seconds": training_seconds,
            "validation_coverage_seconds": validation_seconds,
        }
    return metrics, model


# ---------------------------------------------------------------------------
# Module-level candidate evaluation (picklable for multiprocessing)
# ---------------------------------------------------------------------------

def _failed_candidate(config, target_mode, reason, error=None, timing=None):
    return {
        "fitness": CMA_FAILURE_PENALTY,
        "rejected": True,
        "reject_reason": reason,
        "error": error,
        "target_mode": target_mode,
        "config": config,
        "mean_fitness": 0.0,
        "fold_std": 0.0,
        "coverage_penalty": 0.0,
        "crps": None,
        "coverage_1sigma": None,
        "coverage_2sigma": None,
        "timing": timing or {},
    }


def _eval_candidate_standalone(args_tuple):
    """Module-level candidate evaluation. Picklable for multiprocessing.

    args_tuple layout:
      (normalized_params, device_str, seed, eval_num, target_mode,
       activation, n_folds, n_seeds, candidate_epochs)

    preloaded_data is provided once per worker via _worker_init.
    """
    (
        normalized_params, device_str, seed, eval_num, target_mode,
        activation, n_folds, n_seeds, candidate_epochs,
    ) = args_tuple

    worker_data, worker_n_folds = _get_worker_preloaded_data()
    if worker_data is None:
        raise RuntimeError("_WORKER_PRELOADED_DATA not set; worker initializer did not run")
    preloaded_data = worker_data
    if n_folds is None:
        n_folds = worker_n_folds

    candidate_started = time.perf_counter()

    # Build config from normalized params
    config = _params_to_config_static(
        normalized_params, target_mode, activation, epochs=candidate_epochs,
    )
    config = validate_config(config)

    # Candidate hyperparameters usually change the window tensors, so a full
    # three-fold cache has almost no reuse under CMA and can exceed RAM. Build,
    # consume, and release each fold instead.
    folds = _iter_wf_folds_standalone(config, preloaded_data, n_folds)
    fold_cache_hit = False
    fold_seconds = 0.0

    # Set seeds per-candidate for reproducibility
    param_hash = hashlib.blake2b(
        np.asarray(normalized_params, dtype=float).tobytes(), digest_size=8
    ).digest()
    candidate_seed = (seed + int.from_bytes(param_hash, byteorder="little")) % (2**31)

    device_obj = torch.device(device_str)
    scaler = torch.cuda.amp.GradScaler() if device_obj.type == "cuda" else None

    fold_metrics_list = []
    fold_fitnesses = []
    fold_coverage = []
    training_seconds = 0.0
    coverage_seconds = 0.0

    fold_idx = 0
    while True:
        fold_started = time.perf_counter()
        try:
            train_loader, val_loader, fold_stats = next(folds)
        except StopIteration:
            break
        fold_seconds += time.perf_counter() - fold_started
        fold_seed = (candidate_seed + fold_idx) % (2**31)
        try:
            train_started = time.perf_counter()
            metrics, model = _train_on_fold_standalone(
                config, train_loader, val_loader, fold_stats,
                device_str, scaler, fold_seed,
            )
            training_seconds += time.perf_counter() - train_started
        except Exception as e:
            return _failed_candidate(
                config, target_mode,
                f"fold_{fold_idx}_error: {type(e).__name__}: {e}",
                error=f"{type(e).__name__}: {e}",
                timing={
                    "total_seconds": time.perf_counter() - candidate_started,
                    "fold_build_seconds": fold_seconds,
                    "training_seconds": training_seconds,
                    "coverage_seconds": coverage_seconds,
                    "fold_cache_hit": fold_cache_hit,
                },
            )

        rejected, reason = _metrics_rejected_standalone(metrics, target_mode)
        if rejected:
            return _failed_candidate(
                config, target_mode, reason,
                timing={
                    "total_seconds": time.perf_counter() - candidate_started,
                    "fold_build_seconds": fold_seconds,
                    "training_seconds": training_seconds,
                    "coverage_seconds": coverage_seconds,
                    "fold_cache_hit": fold_cache_hit,
                },
            )

        fold_fit = score_metrics(metrics, target_mode)
        fold_fitnesses.append(fold_fit)
        fold_metrics_list.append(metrics)
        if activation == "npn":
            coverage_started = time.perf_counter()
            coverage = _evaluate_coverage_standalone(
                model, [(train_loader, val_loader, fold_stats)], device_str,
            )
            if coverage is not None:
                fold_coverage.append(coverage)
            coverage_seconds += time.perf_counter() - coverage_started

        del model, train_loader, val_loader, fold_stats
        fold_idx += 1

    if not fold_metrics_list:
        return _failed_candidate(
            config, target_mode, "no_valid_folds",
            timing={
                "total_seconds": time.perf_counter() - candidate_started,
                "fold_build_seconds": fold_seconds,
                "fold_cache_hit": fold_cache_hit,
            },
        )

    # Aggregate: mean fitness minus fold-variance penalty
    mean_fitness = float(np.mean(fold_fitnesses))
    std_fitness = float(np.std(fold_fitnesses))
    fitness = mean_fitness - FOLD_STD_PENALTY * std_fitness

    # Coverage penalty: evaluate PFP uncertainty on all val data
    coverage_penalty = 0.0
    crps = None
    cov1 = cov2 = None
    if fold_coverage:
        crps = float(np.mean([item["crps"] for item in fold_coverage]))
        cov1 = float(np.mean([item["coverage_1sigma"] for item in fold_coverage]))
        cov2 = float(np.mean([item["coverage_2sigma"] for item in fold_coverage]))
        coverage_penalty = (
            COVERAGE_PENALTY_1SIGMA * abs(cov1 - COVERAGE_TARGET_1SIGMA)
            + COVERAGE_PENALTY_2SIGMA * abs(cov2 - COVERAGE_TARGET_2SIGMA)
        )
        fitness -= coverage_penalty

    # Multi-seed averaging
    if n_seeds > 1 and fitness > FITNESS_WORST:
        seed_objectives = [fitness]
        for s in range(1, n_seeds):
            seed_candidate_seed = (candidate_seed + s * 1000) % (2**31)
            seed_fold_fitnesses = []
            seed_fold_coverage = []
            seed_failure = None
            seed_fold_count = 0
            seed_folds = _iter_wf_folds_standalone(config, preloaded_data, n_folds)
            fold_idx = 0
            while True:
                fold_started = time.perf_counter()
                try:
                    train_loader, val_loader, fold_stats = next(seed_folds)
                except StopIteration:
                    break
                fold_seconds += time.perf_counter() - fold_started
                seed_fold_count += 1
                fold_seed = (seed_candidate_seed + fold_idx) % (2**31)
                try:
                    train_started = time.perf_counter()
                    seed_metrics, seed_model = _train_on_fold_standalone(
                        config, train_loader, val_loader, fold_stats,
                        device_str, scaler, fold_seed,
                    )
                    training_seconds += time.perf_counter() - train_started
                except Exception as error:
                    seed_failure = (
                        f"seed_{s}_fold_{fold_idx}_error: "
                        f"{type(error).__name__}: {error}"
                    )
                    break
                rejected, reason = _metrics_rejected_standalone(
                    seed_metrics, target_mode
                )
                if rejected:
                    seed_failure = f"seed_{s}_fold_{fold_idx}: {reason}"
                    break
                seed_fold_fitnesses.append(
                    score_metrics(seed_metrics, target_mode)
                )
                if activation == "npn":
                    coverage_started = time.perf_counter()
                    seed_coverage = _evaluate_coverage_standalone(
                        seed_model,
                        [(train_loader, val_loader, fold_stats)],
                        device_str,
                    )
                    if seed_coverage is not None:
                        seed_fold_coverage.append(seed_coverage)
                    coverage_seconds += time.perf_counter() - coverage_started
                del seed_model
                del train_loader, val_loader, fold_stats
                fold_idx += 1
            if seed_failure is not None or len(seed_fold_fitnesses) != seed_fold_count:
                return _failed_candidate(
                    config, target_mode,
                    seed_failure or f"seed_{s}_incomplete_folds",
                    timing={
                        "total_seconds": time.perf_counter() - candidate_started,
                        "fold_build_seconds": fold_seconds,
                        "training_seconds": training_seconds,
                        "coverage_seconds": coverage_seconds,
                        "fold_cache_hit": fold_cache_hit,
                    },
                )
            seed_mean = float(np.mean(seed_fold_fitnesses))
            seed_std = float(np.std(seed_fold_fitnesses))
            seed_objective = seed_mean - FOLD_STD_PENALTY * seed_std
            if seed_fold_coverage:
                seed_cov1 = float(np.mean([
                    item["coverage_1sigma"] for item in seed_fold_coverage
                ]))
                seed_cov2 = float(np.mean([
                    item["coverage_2sigma"] for item in seed_fold_coverage
                ]))
                seed_objective -= (
                    COVERAGE_PENALTY_1SIGMA
                    * abs(seed_cov1 - COVERAGE_TARGET_1SIGMA)
                    + COVERAGE_PENALTY_2SIGMA
                    * abs(seed_cov2 - COVERAGE_TARGET_2SIGMA)
                )
            seed_objectives.append(seed_objective)
        fitness = float(np.mean(seed_objectives))

    # Aggregate metrics
    agg = {}
    for key in fold_metrics_list[0]:
        vals = [fm[key] for fm in fold_metrics_list]
        if isinstance(vals[0], (int, float)):
            agg[key] = float(np.mean(vals))
        else:
            agg[key] = vals[-1]
    agg["fold_std"] = std_fitness

    return {
        "fitness": fitness,
        "rejected": False,
        "reject_reason": "",
        "error": None,
        "target_mode": target_mode,
        "config": config,
        "mean_fitness": mean_fitness,
        "fold_std": std_fitness,
        "main_correlation": agg["main_correlation"],
        "directional_accuracy": agg["directional_accuracy"],
        "long_short_edge": agg["long_short_edge"],
        "strategy_net_return": agg["strategy_net_return"],
        "strategy_threshold": fold_metrics_list[-1].get("strategy_threshold", 0.0),
        "trade_coverage": agg["trade_coverage"],
        "val_loss": agg["val_loss"],
        "coverage_penalty": coverage_penalty,
        "crps": crps,
        "coverage_1sigma": cov1,
        "coverage_2sigma": cov2,
        "avg_posterior_std": agg.get("avg_posterior_std", 0.0),
        "timing": {
            "total_seconds": time.perf_counter() - candidate_started,
            "fold_build_seconds": fold_seconds,
            "training_seconds": training_seconds,
            "coverage_seconds": coverage_seconds,
            "fold_cache_hit": fold_cache_hit,
        },
    }


# ---------------------------------------------------------------------------
# Module-level uncertainty evaluation (for coverage penalty)
# ---------------------------------------------------------------------------

def _evaluate_coverage_standalone(model, folds, device_str):
    """Evaluate uncertainty coverage using PFP. Returns CRPS + coverage dict."""
    from src.probabilistic import student_t_crps_numpy

    if not hasattr(model, "predict_with_pfp"):
        return None

    model.eval()
    device_obj = torch.device(device_str)
    all_mean, all_std, all_scale, all_target = [], [], [], []
    df = None

    with torch.no_grad():
        for _train_loader, val_loader, _fold_stats in folds:
            for x_price, target in val_loader:
                x_price = x_price.to(device_obj, dtype=torch.float32)
                ws = model.window_size
                nf = model.num_features
                if x_price.dim() == 2:
                    x_price = x_price.reshape(-1, ws, nf)
                try:
                    pfp = model.predict_with_pfp(x_price)
                except (ValueError, RuntimeError):
                    return None
                all_mean.append(pfp["mean"].cpu())
                all_std.append(pfp["total_std"].cpu())
                all_scale.append(pfp["student_t_scale"].cpu())
                all_target.append(target.cpu())
                df = float(pfp["student_t_df"].cpu())

    if not all_mean:
        return None

    mean_np = torch.cat(all_mean).numpy().ravel()
    std_np = torch.cat(all_std).numpy().ravel()
    scale_np = torch.cat(all_scale).numpy().ravel()
    target_np = torch.cat(all_target).numpy().ravel()

    valid = (
        np.isfinite(mean_np)
        & np.isfinite(std_np)
        & np.isfinite(scale_np)
        & np.isfinite(target_np)
        & (std_np > 1e-10)
    )
    if valid.sum() < 10:
        return None

    mean_np = mean_np[valid]
    std_np = std_np[valid]
    scale_np = scale_np[valid]
    target_np = target_np[valid]

    crps = float(np.mean(student_t_crps_numpy(
        mean_np, scale_np, df, target_np
    )))
    cov1 = float(np.mean(np.abs(target_np - mean_np) <= std_np))
    cov2 = float(np.mean(np.abs(target_np - mean_np) <= 2 * std_np))

    return {"crps": crps, "coverage_1sigma": cov1, "coverage_2sigma": cov2}


# ---------------------------------------------------------------------------
# Module-level config encoding (for multiprocessing)
# ---------------------------------------------------------------------------

def _decode_parameter(name, normalized, bounds):
    low, high = bounds[name]
    normalized = float(normalized)
    if name in {"learning_rate", "prior_std", "max_beta"}:
        return math.exp(math.log(low) + normalized * math.log(high / low))
    return low + normalized * (high - low)


def _encode_parameter(name, value, bounds):
    low, high = bounds[name]
    value = float(value)
    if name in {"learning_rate", "prior_std", "max_beta"}:
        return math.log(value / low) / math.log(high / low)
    return (value - low) / (high - low)


def _params_to_config_standalone(normalized_params, target_mode, activation, epochs=50):
    """Build config from normalized params. Module-level for multiprocessing."""
    config = get_default_config()

    if normalized_params is not None:
        param_names = _PARAM_NAMES_FOR_MODE(target_mode)
        bounds = _PARAM_BOUNDS_FOR_MODE(target_mode)
        for i, param_name in enumerate(param_names):
            val = _decode_parameter(param_name, normalized_params[i], bounds)
            if param_name in ["horizon", "hidden_size", "window_size", "volatility_window"]:
                config[param_name] = int(round(val))
            else:
                config[param_name] = float(val)

    config["epochs"] = int(epochs)
    config["patience"] = min(15, max(1, int(epochs)))
    config["min_epochs"] = min(20, max(1, int(epochs)))
    config["batch_size"] = 512
    config["likelihood"] = "gaussian"
    config["activation"] = activation
    config["max_beta"] = config.get("max_beta", 1.0)
    config["beta_warmup_epochs"] = 2
    config["beta_schedule"] = "cosine"
    config["target_mode"] = target_mode
    config["allow_discounted_return_target"] = target_mode == "delayed_reward"
    config["num_features"] = 6
    config["predict_mu"] = True
    if target_mode == "forward_return":
        config["fee_bps"] = 4.0
        config["trade_threshold"] = 0.0
        config["threshold_sweep"] = [0.0, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005]
    elif target_mode == "volatility":
        config["num_features"] = 6
        config["predict_mu"] = True
        config["eb_enabled"] = True
        config["eb_burnin_epochs"] = 3
        config["volatility_window"] = config.get("volatility_window", 30)
        config["max_beta"] = config.get("max_beta", 0.01)
        config["fee_bps"] = 0.0
        config["threshold_sweep"] = []

    return config


def _PARAM_BOUNDS_FOR_MODE(target_mode):
    if target_mode == "forward_return":
        return {
            # Log scaling gives each order of magnitude equal search volume.
            # Bounds exclude the unstable region observed in the all-data run.
            "learning_rate": (0.0001, 0.0035),
            "horizon": (5, 120),
            "hidden_size": (32, 160),
            "prior_std": (0.03, 0.3),
            "rho_init": (-5.0, -2.0),
            "window_size": (20, 160),
        }
    if target_mode == "volatility":
        return {
            "learning_rate": (0.0001, 0.01),
            "horizon": (5, 120),
            "hidden_size": (32, 256),
            "prior_std": (0.01, 1.0),
            "rho_init": (-5.0, 1.0),
            "volatility_window": (10, 120),
            "max_beta": (0.001, 0.1),
        }
    return {
        "learning_rate": (0.0001, 0.01),
        "gamma": (0.90, 0.9999),
        "horizon": (200, 3000),
        "hidden_size": (32, 512),
        "prior_std": (0.05, 3.0),
        "rho_init": (-5.0, 1.0),
        "window_size": (50, 500),
    }


def _PARAM_NAMES_FOR_MODE(target_mode):
    return list(_PARAM_BOUNDS_FOR_MODE(target_mode).keys())


# Alias for use inside _eval_candidate_standalone
_params_to_config_static = _params_to_config_standalone


# ---------------------------------------------------------------------------
# CMAOptimizer
# ---------------------------------------------------------------------------

class CMAOptimizer:

    def __init__(
        self,
        asset_files,
        generations=50,
        population=40,
        target_mode="delayed_reward",
        activation="npn",
        seed=42,
        start_config=None,
        n_folds=N_FOLDS,
        n_seeds=1,
        held_out_frac=0.10,
        n_workers="auto",
        exchange=None,
        symbol=None,
        max_rows=150000,
        candidate_epochs=50,
        device="auto",
    ):
        self.asset_files = asset_files
        self.generations = generations
        self.population = population
        self.target_mode = target_mode
        self.activation = activation
        self.seed = int(seed)
        self.n_folds = n_folds
        self.n_seeds = n_seeds
        self.held_out_frac = held_out_frac
        self.exchange = exchange
        self.symbol = symbol
        self.max_rows = None if max_rows is None else int(max_rows)
        if self.max_rows is not None and self.max_rows <= 0:
            raise ValueError("max_rows must be positive or None")
        self.candidate_epochs = int(candidate_epochs)
        if self.candidate_epochs <= 0:
            raise ValueError("candidate_epochs must be positive")
        self._n_workers_request = n_workers
        if activation != "npn":
            raise ValueError("CMA uncertainty evaluation requires activation='npn'")
        if self.n_folds < 1 or self.n_seeds < 1:
            raise ValueError("n_folds and n_seeds must be positive")
        if not 0.0 < self.held_out_frac < 0.5:
            raise ValueError("held_out_frac must be between 0 and 0.5")
        self.start_config = (
            self._read_config_file(start_config) if start_config else None
        )
        self.device_request = device

        import logging

        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO, format="%(message)s")

        if target_mode == "forward_return":
            self.param_bounds = _PARAM_BOUNDS_FOR_MODE(target_mode)
        elif target_mode == "volatility":
            self.param_bounds = _PARAM_BOUNDS_FOR_MODE(target_mode)
        else:
            self.param_bounds = _PARAM_BOUNDS_FOR_MODE(target_mode)

        self.param_names = list(self.param_bounds.keys())

        self.x0 = self._get_initial_params()
        self.sigma0 = 0.18

        self.evaluation_count = 0
        self.best_fitness = -float("inf")
        self.best_params = None
        self.best_config = None
        self.best_metrics = None
        self.best_entry = None
        self.output_dir = None
        self.results_log = deque(maxlen=250)
        self._executor = None
        self._worker_data_dir = None
        self._candidate_cache = OrderedDict()
        self._objective_trace = []
        self._generation_timings = []
        self._serialization_seconds = 0.0
        self.phase_timings = {}

        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                # The bounded benchmark is consistently faster on Apple CPU
                # than MPS; keep MPS available as an explicit request.
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA requested but unavailable")
            if self.device.type == "mps" and not torch.backends.mps.is_available():
                raise ValueError("MPS requested but unavailable")
        _configure_worker_threads()

        preload_started = time.perf_counter()
        self.preloaded_data, self.held_out_data = self._preload_data()
        self.phase_timings["parquet_preload_split_seconds"] = time.perf_counter() - preload_started
        selected_rows = sum(
            int(item["selected_rows"]) for item in self.data_manifest.values()
        )
        self.n_workers = _resolve_worker_count(
            self._n_workers_request, population, max_rows=selected_rows,
            candidate_epochs=self.candidate_epochs, n_folds=self.n_folds,
        )
        if self.n_workers > 1 and self.device.type != "cpu":
            self.logger.warning(
                "n_workers=%d disabled on %s; accelerator candidates must run "
                "in one process", self.n_workers, self.device,
            )
            self.n_workers = 1
        self.scaler = (
            torch.cuda.amp.GradScaler() if self.device.type == "cuda" else None
        )

    @staticmethod
    def _read_config_file(path):
        with open(path) as f:
            data = json.load(f)
        for key in ("best_config", "best_parameters", "config"):
            if isinstance(data, dict) and isinstance(data.get(key), dict):
                return data[key]
        if isinstance(data, dict):
            return data
        raise ValueError(f"Config file must contain a JSON object: {path}")

    def _get_initial_params(self):
        if self.start_config:
            best_params = self.start_config
        elif self.target_mode == "forward_return":
            best_params = {
                "learning_rate": 0.001,
                "horizon": 30,
                "hidden_size": 96,
                "prior_std": 0.05,
                "rho_init": -3.0,
                "window_size": 120,
            }
        elif self.target_mode == "volatility":
            best_params = {
                "learning_rate": 0.001,
                "horizon": 30,
                "hidden_size": 128,
                "prior_std": 0.05,
                "rho_init": -3.0,
                "volatility_window": 30,
                "max_beta": 0.01,
            }
        else:
            best_params = {
                "learning_rate": 0.001,
                "gamma": 1.0,
                "horizon": 200,
                "hidden_size": 128,
                "prior_std": 0.1,
                "rho_init": -3.0,
                "window_size": 120,
            }

        x0 = []
        for param in self.param_names:
            current_val = best_params.get(
                param,
                (self.param_bounds[param][0] + self.param_bounds[param][1]) / 2,
            )
            low, high = self.param_bounds[param]
            normalized = _encode_parameter(param, current_val, self.param_bounds)
            x0.append(np.clip(normalized, 0, 1))

        return x0

    def _set_eval_seed(self, normalized_params=None):
        if normalized_params is not None:
            h = hashlib.blake2b(normalized_params.tobytes(), digest_size=8).digest()
            param_hash = int.from_bytes(h, byteorder="little")
            eval_seed = (self.seed + param_hash) % (2**31)
        else:
            eval_seed = self.seed + self.evaluation_count
        np.random.seed(eval_seed)
        torch.manual_seed(eval_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(eval_seed)

    def _preload_data(self):
        """Load all asset data, split into train_val and held_out test."""
        data = {}
        test_data = {}
        self.data_manifest = {}
        self.logger.info("Pre-loading all asset data...")
        for i, asset_file in enumerate(self.asset_files):
            asset_name = f"asset_{i}"
            if not str(asset_file).lower().endswith(".parquet"):
                raise ValueError(
                    f"CMA-ES production training accepts Parquet inputs only, got: {asset_file}"
                )
            df = read_parquet_market_data(
                asset_file, tail_rows=self.max_rows,
                exchange=self.exchange, symbol=self.symbol,
            )
            df = canonicalize_market_data(
                df, exchange=self.exchange, symbol=self.symbol
            )
            n = len(df)
            held_out_n = max(1, int(n * self.held_out_frac))
            defaults = get_default_config()
            max_horizon = self.param_bounds.get(
                "horizon", (defaults["horizon"], defaults["horizon"])
            )[1]
            max_window = self.param_bounds.get(
                "window_size", (defaults["window_size"], defaults["window_size"])
            )[1]
            gap = int(max_horizon + max_window)
            train_val_n = n - held_out_n - gap
            if train_val_n <= 0:
                raise ValueError(
                    f"Not enough data for asset {asset_name}: n={n}, "
                    f"held_out_frac={self.held_out_frac}"
                )
            data[asset_name] = df.slice(0, train_val_n)
            test_start = train_val_n + gap
            test_data[asset_name] = df.slice(test_start, n - test_start)
            timestamp_col = "timestamp" if "timestamp" in df.columns else None
            self.data_manifest[asset_name] = {
                "source": asset_file, "selected_rows": n,
                "train_validation_rows": train_val_n,
                "embargo_rows": gap, "held_out_rows": n - test_start,
                "selected_start": str(df[timestamp_col][0]) if timestamp_col else None,
                "selected_end": str(df[timestamp_col][-1]) if timestamp_col else None,
                "held_out_start": (
                    str(df[timestamp_col][test_start]) if timestamp_col else None
                ),
            }
        self.logger.info("Data pre-loading complete. Train-val + held-out split done.")
        return data, test_data

    # ------------------------------------------------------------------ #
    # Walk-forward fold builder
    # ------------------------------------------------------------------ #

    def _build_wf_folds(self, config):
        """Build walk-forward CV folds. Delegates to standalone function."""
        return _build_wf_folds_standalone(config, self.preloaded_data, self.n_folds)

    def _make_fold_from_slices(self, config, train_start, train_end, val_start, val_end):
        return _make_fold_from_slices_standalone(
            config, train_start, train_end, val_start, val_end, self.preloaded_data,
        )

    # ------------------------------------------------------------------ #
    # Rejection gates
    # ------------------------------------------------------------------ #

    def _metrics_rejected(self, metrics, target_mode=None):
        """Return (rejected, reason) for clearly-bad configs."""
        return _metrics_rejected_standalone(metrics, target_mode or self.target_mode)

    # ------------------------------------------------------------------ #
    # Reshape wrapper
    # ------------------------------------------------------------------ #

    class _Reshape3DLoader:
        """Wraps a TensorBatchLoader, reshaping 2D (N, W*F) back to 3D (N, W, F)."""
        def __init__(self, loader, window_size, num_features):
            self._loader = loader
            self._ws = window_size
            self._nf = num_features
            self.dataset = loader.dataset
        def __len__(self):
            return len(self._loader)
        def __iter__(self):
            for tensors in self._loader:
                x, y = tensors[0], tensors[1]
                yield x.reshape(-1, self._ws, self._nf), y

    # ------------------------------------------------------------------ #
    # Single-fold training
    # ------------------------------------------------------------------ #

    def _train_on_fold(self, config, train_loader, val_loader, asset_stats):
        """Train on one fold and return metrics dict."""
        metrics, model = _train_on_fold_standalone(
            config, train_loader, val_loader, asset_stats,
            str(self.device), self.scaler, self.seed,
        )
        del model
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return metrics

    # ------------------------------------------------------------------ #
    # Config encoding / decoding
    # ------------------------------------------------------------------ #

    def _params_to_config(self, normalized_params):
        config = get_default_config()

        if normalized_params is not None:
            for i, param_name in enumerate(self.param_names):
                val = _decode_parameter(
                    param_name, normalized_params[i], self.param_bounds
                )
                if param_name in ["horizon", "hidden_size", "window_size", "volatility_window"]:
                    config[param_name] = int(round(val))
                else:
                    config[param_name] = float(val)

        config["epochs"] = self.candidate_epochs
        config["patience"] = min(15, self.candidate_epochs)
        config["min_epochs"] = min(20, self.candidate_epochs)
        config["batch_size"] = 512
        config["likelihood"] = "gaussian"
        config["activation"] = self.activation
        config["max_beta"] = config.get("max_beta", 1.0)
        config["beta_warmup_epochs"] = 2
        config["beta_schedule"] = "cosine"
        config["target_mode"] = self.target_mode
        config["allow_discounted_return_target"] = self.target_mode == "delayed_reward"
        config["num_features"] = 6
        config["predict_mu"] = True
        if self.target_mode == "forward_return":
            config["fee_bps"] = 4.0
            config["trade_threshold"] = 0.0
            config["threshold_sweep"] = [
                0.0, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005,
            ]
        elif self.target_mode == "volatility":
            config["num_features"] = 6
            config["eb_enabled"] = True
            config["eb_burnin_epochs"] = 3
            config["volatility_window"] = config.get("volatility_window", 30)
            config["max_beta"] = config.get("max_beta", 0.01)
            config["fee_bps"] = 0.0
            config["threshold_sweep"] = []

        return config

    def _config_to_normalized_params(self, config):
        normalized = []
        for param_name in self.param_names:
            low, high = self.param_bounds[param_name]
            value = config.get(param_name, (low + high) / 2)
            normalized.append(np.clip(
                _encode_parameter(param_name, value, self.param_bounds), 0, 1
            ))
        return np.array(normalized, dtype=float)

    def _write_best_checkpoint(self, entry):
        if self.output_dir is None or self.best_params is None:
            return
        best_config = self._params_to_config(self.best_params)
        checkpoint = {
            "best_fitness": self.best_fitness,
            "best_params": dict(zip(self.param_names, self.best_params.tolist())),
            "best_parameters": best_config,
            "best_config": best_config,
            "best_metrics": self.best_metrics,
            "best_entry": entry,
            "total_evaluations": self.evaluation_count,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "asset_files": self.asset_files,
            "market_selection": {
                "exchange": self.exchange, "symbol": self.symbol,
                "max_rows": self.max_rows,
            },
            "target_mode": self.target_mode,
            "activation": self.activation,
            "n_folds": self.n_folds,
            "exchange": self.exchange,
            "symbol": self.symbol,
            "max_rows": self.max_rows,
            "candidate_epochs": self.candidate_epochs,
            "data_manifest": self.data_manifest,
        }
        _atomic_json_write(checkpoint, os.path.join(self.output_dir, "best_checkpoint.json"))

    # ------------------------------------------------------------------ #
    # CMA state save/load (for resume)
    # ------------------------------------------------------------------ #

    def _save_cma_state(self, es, gen, stale, prev_best):
        """Pickle CMA state + optimizer bookkeeping for resume."""
        if self.output_dir is None:
            return
        state = {
            "state_version": 2,
            "target_mode": getattr(self, "target_mode", None),
            "param_names": list(getattr(self, "param_names", [])),
            "es": es,
            "gen": gen,
            "stale": stale,
            "prev_overall_best": prev_best,
            "best_fitness": self.best_fitness,
            "best_params": self.best_params,
            "best_config": self.best_config,
            "best_metrics": self.best_metrics,
            "best_entry": self.best_entry,
            "evaluation_count": self.evaluation_count,
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.random.get_rng_state(),
        }
        out_file = os.path.join(self.output_dir, "cma_state.pkl")
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=self.output_dir, suffix=".tmp",
        )
        try:
            with os.fdopen(tmp_fd, "wb") as f:
                pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, out_file)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    @staticmethod
    def _load_cma_state(path):
        """Load pickled CMA state from a previous run."""
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ #
    # Multiprocessing infrastructure
    # ------------------------------------------------------------------ #

    def _build_payload(self, normalized_params, eval_num):
        """Build the argument tuple for _eval_candidate_standalone."""
        return (
            np.asarray(normalized_params, dtype=float),
            str(self.device),
            self.seed,
            eval_num,
            self.target_mode,
            self.activation,
            self.n_folds,
            self.n_seeds,
            self.candidate_epochs,
        )

    def _candidate_cache_key(self, normalized_params):
        values = np.ascontiguousarray(normalized_params, dtype=np.float64)
        return hashlib.sha256(values.tobytes()).hexdigest()

    def _cache_candidate_result(self, key, result):
        self._candidate_cache[key] = result
        self._candidate_cache.move_to_end(key)
        while len(self._candidate_cache) > 2048:
            self._candidate_cache.popitem(last=False)

    def _candidate_result(self, solution, eval_num):
        key = self._candidate_cache_key(solution)
        cached = self._candidate_cache.get(key)
        if cached is not None:
            self._candidate_cache.move_to_end(key)
            result = dict(cached)
            timing = dict(result.get("timing", {}))
            timing["result_cache_hit"] = True
            timing["total_seconds"] = 0.0
            result["timing"] = timing
            return result
        result = _eval_candidate_standalone(self._build_payload(solution, eval_num))
        self._cache_candidate_result(key, result)
        return result

    def _maybe_start_executor(self):
        """Create a ProcessPoolExecutor if n_workers > 1; fall back to sequential."""
        if self.n_workers <= 1:
            return
        try:
            start_method = "fork" if sys.platform.startswith("linux") else "spawn"
            import torch.multiprocessing as _tmp
            ctx = _tmp.get_context(start_method)
            worker_data = self.preloaded_data
            if start_method == "spawn":
                staging_started = time.perf_counter()
                self._worker_data_dir = tempfile.mkdtemp(
                    prefix="delayed_rewards_cma_", dir=None,
                )
                # mkdtemp creates the leaf; staging owns creation so an incomplete
                # descriptor can never be observed by a worker.
                os.rmdir(self._worker_data_dir)
                worker_data = _stage_worker_data(
                    self.preloaded_data, self._worker_data_dir,
                )
                self.phase_timings["worker_data_staging_seconds"] = (
                    time.perf_counter() - staging_started
                )
            self._executor = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(worker_data, self.n_folds),
            )
            self.logger.info(
                "Parallel eval enabled: %d workers (start=%s)",
                self.n_workers, start_method,
            )
        except Exception as e:
            self._cleanup_worker_data()
            self.logger.warning(
                "ProcessPoolExecutor unavailable (%s: %s); falling back to sequential.",
                type(e).__name__, e,
            )
            self._executor = None
            self.n_workers = 1

    def _shutdown_executor(self):
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
        finally:
            self._cleanup_worker_data()

    def _cleanup_worker_data(self):
        directory = getattr(self, "_worker_data_dir", None)
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
            self._worker_data_dir = None

    def _eval_generation(self, solutions):
        """Evaluate all candidates in a generation, parallel or sequential."""
        if self._executor is None:
            _set_worker_preloaded_data(self.preloaded_data, self.n_folds)
            fitnesses = []
            with _preserve_parent_rng_state():
                for solution in solutions:
                    eval_num = self.evaluation_count + 1
                    result = self._candidate_result(solution, eval_num)
                    fitnesses.append(self._record_result(eval_num, solution, result))
            return fitnesses
        return self._eval_generation_parallel(solutions)

    def _eval_generation_parallel(self, solutions):
        """Parallel candidate evaluation via ProcessPoolExecutor."""
        executor = self._executor
        assert executor is not None
        base_eval = self.evaluation_count
        results = [None] * len(solutions)
        missing = OrderedDict()
        for index, solution in enumerate(solutions):
            key = self._candidate_cache_key(solution)
            cached = self._candidate_cache.get(key)
            if cached is not None:
                result = dict(cached)
                timing = dict(result.get("timing", {}))
                timing["result_cache_hit"] = True
                timing["total_seconds"] = 0.0
                result["timing"] = timing
                results[index] = result
            else:
                missing.setdefault(key, []).append(index)

        future_items = {}
        for indexes in missing.values():
            index = indexes[0]
            payload = self._build_payload(solutions[index], base_eval + index + 1)
            future = executor.submit(_eval_candidate_standalone, payload)
            future_items[future] = indexes

        failure = None
        for future in as_completed(future_items):
            indexes = future_items[future]
            try:
                result = future.result()
                key = self._candidate_cache_key(solutions[indexes[0]])
                self._cache_candidate_result(key, result)
                results[indexes[0]] = result
                for index in indexes[1:]:
                    duplicate = dict(result)
                    timing = dict(duplicate.get("timing", {}))
                    timing["result_cache_hit"] = True
                    timing["total_seconds"] = 0.0
                    duplicate["timing"] = timing
                    results[index] = duplicate
            except Exception as error:
                if failure is None:
                    failure = error
        if failure is not None:
            self.logger.warning(
                "Parallel generation failed (%s: %s); falling back to sequential.",
                type(failure).__name__, failure,
            )
            self._shutdown_executor()
            self.n_workers = 1
            _set_worker_preloaded_data(self.preloaded_data, self.n_folds)
            with _preserve_parent_rng_state():
                for index, result in enumerate(results):
                    if result is None:
                        results[index] = self._candidate_result(
                            solutions[index], base_eval + index + 1
                        )

        fitnesses = []
        for i, (sol, res) in enumerate(zip(solutions, results)):
            eval_num = base_eval + i + 1
            cost = self._record_result(eval_num, sol, res)
            fitnesses.append(cost)
        return fitnesses

    # ------------------------------------------------------------------ #
    # CMA objective (walk-forward + rejection + fold-variance + coverage)
    # ------------------------------------------------------------------ #

    def objective(self, normalized_params):
        """Evaluate one candidate through the same isolated worker path as CMA."""
        _set_worker_preloaded_data(self.preloaded_data, self.n_folds)
        eval_num = self.evaluation_count + 1
        with _preserve_parent_rng_state():
            result = _eval_candidate_standalone(
                self._build_payload(normalized_params, eval_num)
            )
        return self._record_result(eval_num, normalized_params, result)

    def _record_result(self, eval_num, x, result):
        """Record a candidate result from parallel evaluation."""
        self.evaluation_count = eval_num
        fitness = result["fitness"]
        # A constant penalty makes a failed generation rank-flat, so CMA cannot
        # move back toward its known-finite initialization.  The small distance
        # term provides deterministic ordering without pretending a failed run
        # has a measured predictive score.
        candidate = np.asarray(x, dtype=float)
        safe_center = np.asarray(
            getattr(self, "x0", np.full_like(candidate, 0.5)), dtype=float
        )
        failure_cost = CMA_FAILURE_PENALTY + float(
            np.square(candidate - safe_center).sum()
        )
        cost = failure_cost if result.get("error") or result["rejected"] else -fitness
        self._objective_trace.append({
            "evaluation": eval_num,
            "candidate": self._candidate_cache_key(x),
            "cost": float(cost),
            "rejected": bool(result["rejected"]),
            "reason": result.get("reject_reason", ""),
            "timing": result.get("timing", {}),
        })

        if result.get("error"):
            self.logger.warning("Eval %d runtime error: %s", eval_num, result["error"])
            return failure_cost

        if result["rejected"]:
            self.logger.info(
                "Eval %3d: REJECTED (%s)", eval_num, result["reject_reason"],
            )
            return failure_cost

        config = result["config"]
        result_entry = {
            "evaluation": eval_num,
            "fitness": fitness,
            "mean_fold_fitness": result["mean_fitness"],
            "fold_std": result["fold_std"],
            "main_correlation": result["main_correlation"],
            "directional_accuracy": result["directional_accuracy"],
            "long_short_edge": result["long_short_edge"],
            "strategy_net_return": result["strategy_net_return"],
            "strategy_threshold": result["strategy_threshold"],
            "trade_coverage": result["trade_coverage"],
            "val_loss": result["val_loss"],
            "lr": config["learning_rate"],
            "gamma": config["gamma"],
            "horizon": config["horizon"],
            "hidden_size": config["hidden_size"],
            "prior_std": config["prior_std"],
            "rho_init": config["rho_init"],
            "window_size": config["window_size"],
            "coverage_penalty": result["coverage_penalty"],
            "crps": result["crps"],
            "coverage_1sigma": result["coverage_1sigma"],
            "coverage_2sigma": result["coverage_2sigma"],
        }

        self.results_log.append(result_entry)

        if fitness > self.best_fitness:
            self.best_fitness = fitness
            self.best_params = np.asarray(x, dtype=float).copy()
            self.best_config = config.copy()
            self.best_metrics = result
            self.best_entry = result_entry.copy()
            self._write_best_checkpoint(result_entry)
            self.logger.info(f"*** NEW BEST (parallel): fitness={fitness:.4f} ***")

        parameter_summary = (
            f"lr={config['learning_rate']:.4f} "
            f"horizon={config['horizon']:4d} hidden={config['hidden_size']:3d}"
        )
        if self.target_mode == "delayed_reward":
            parameter_summary += f" gamma={config['gamma']:.4f}"
        self.logger.info(
            "Eval %3d: fitness=%.4f corr=%.4f dir=%.4f net=%.6f | %s",
            eval_num, fitness,
            result["main_correlation"], result["directional_accuracy"],
            result["strategy_net_return"], parameter_summary,
        )
        return -fitness

    def _performance_report(self, search_wall_seconds):
        timings = [item.get("timing", {}) for item in self._objective_trace]
        candidate_seconds = sum(float(item.get("total_seconds", 0.0)) for item in timings)
        measured = len(self._objective_trace)
        throughput = measured / search_wall_seconds if search_wall_seconds > 0 else 0.0
        default_evaluations = 50 * 40
        completed_generations = len(self._generation_timings)
        steady_evaluations = max(0, measured - self.population)
        steady_seconds = sum(self._generation_timings[1:])
        steady_throughput = (
            steady_evaluations / steady_seconds
            if steady_evaluations > 0 and steady_seconds > 0
            else throughput
        )
        projection_basis = (
            "post-first-generation throughput plus measured worker startup"
            if completed_generations > 1
            else "single measured generation throughput (worker startup not amortized)"
        )
        startup_seconds = 0.0
        if self._generation_timings and steady_throughput > 0:
            startup_seconds = max(
                0.0,
                self._generation_timings[0] - self.population / steady_throughput,
            )
        return {
            "measured_evaluations": measured,
            "search_wall_seconds": float(search_wall_seconds),
            "candidate_process_seconds": candidate_seconds,
            "effective_parallelism": (
                candidate_seconds / search_wall_seconds if search_wall_seconds > 0 else 0.0
            ),
            "candidates_per_second": throughput,
            "steady_state_candidates_per_second": steady_throughput,
            "fold_cache_hits": sum(bool(item.get("fold_cache_hit")) for item in timings),
            "result_cache_hits": sum(bool(item.get("result_cache_hit")) for item in timings),
            "generation_seconds": list(self._generation_timings),
            "state_serialization_seconds": float(self._serialization_seconds),
            "default_budget": {"generations": 50, "population": 40,
                               "evaluations": default_evaluations},
            "projected_default_search_seconds": (
                startup_seconds + default_evaluations / steady_throughput
                if steady_throughput > 0 else None
            ),
            "projection_assumption": (
                f"linear scaling at {projection_basis}; excludes one final held-out "
                "retraining and is not a completed default-budget run"
            ),
            "completed_generations": completed_generations,
            "objective_trace_sha256": _objective_trace_hash(self._objective_trace),
        }

    # ------------------------------------------------------------------ #
    # Held-out test evaluation
    # ------------------------------------------------------------------ #

    def _evaluate_held_out(self, best_config):
        """Retrain best config on all train_val data, evaluate on held-out test."""
        if not self.held_out_data:
            self.logger.warning("No held-out test data available.")
            return None, None

        self.logger.info(
            "Evaluating best config on held-out test set..."
        )
        config = best_config.copy()
        config["epochs"] = config.get("epochs", 50)
        config["patience"] = config.get("patience", 15)
        selected_threshold = _finite_float(
            (self.best_metrics or {}).get("strategy_threshold"),
            config.get("trade_threshold", 0.0),
        )
        config["trade_threshold"] = selected_threshold
        config["threshold_sweep"] = [selected_threshold]

        min_len = min(len(df) for df in self.preloaded_data.values())
        split = int(min_len * 0.85)
        purge = config["window_size"] + config["horizon"]
        fold = _make_fold_from_slices_standalone(
            config, 0, split - purge, split, min_len, self.preloaded_data
        )
        if fold is None:
            self.logger.warning("No purged train/validation data for held-out retrain.")
            return None, None
        train_loader, val_loader, asset_stats = fold
        train_n = len(train_loader.dataset)
        val_n = len(val_loader.dataset)
        train_W, train_F = asset_stats["_window_shape"]
        asset_names = [name for name in asset_stats if not name.startswith("_")]
        if len(asset_names) != 1:
            raise RuntimeError(
                "held-out baseline evaluation currently requires one market stream"
            )
        train_target_median, train_target_iqr = asset_stats[
            asset_names[0]
        ]["target_stats"]
        val_medians = asset_stats["_val_target_medians"].numpy()
        val_iqrs = asset_stats["_val_target_iqrs"].numpy()

        # Build test loader from held-out data
        test_sources = []
        all_test_target_medians, all_test_target_iqrs = [], []
        test_asset_stats = {}
        for asset_name, df in self.held_out_data.items():
            preprocessor = BitcoinPreprocessor(
                gamma=config["gamma"],
                horizon=config["horizon"],
                target_mode=config.get("target_mode", "forward_return"),
                target_price_col=config.get("target_price_col", "close"),
            )
            # Use train_val stats for normalization (no leakage)
            if asset_name in asset_stats:
                preprocessor.input_stats = asset_stats[asset_name]["input_stats"]
                preprocessor.target_stats = asset_stats[asset_name]["target_stats"]
                preprocessor._return_clip_bounds = asset_stats[asset_name]["return_clip_bounds"]
            else:
                raise RuntimeError(
                    f"held-out asset {asset_name} has no training normalization statistics"
                )
            test_asset_stats[asset_name] = {
                "input_stats": preprocessor.input_stats,
                "target_stats": preprocessor.target_stats,
            }
            tx, ty = preprocessor.preprocess_for_training(
                df, config["window_size"], fit_stats=False
            )
            if len(tx) > 0:
                from src.data_preparation import evaluation_stride, window_start_indices
                mask = contiguous_target_mask(
                    df, lookback=config["window_size"], horizon=config["horizon"],
                    target_count=len(ty),
                )
                starts = window_start_indices(
                    tx, ty, config["window_size"],
                    stride=evaluation_stride(config["window_size"], config["horizon"]),
                    mask=mask,
                )
                if len(starts) > 0:
                    test_sources.append((tx, ty, starts))
                    target_median, target_iqr = preprocessor.target_stats
                    all_test_target_medians.append(
                        np.full(len(starts), target_median, dtype=np.float32)
                    )
                    all_test_target_iqrs.append(
                        np.full(len(starts), target_iqr, dtype=np.float32)
                    )

        if not test_sources:
            self.logger.warning("No held-out test windows.")
            return None, None

        test_F = test_sources[0][0].shape[1]

        # Per-sample stats for test set
        if all_test_target_medians:
            test_asset_stats["_val_target_medians"] = torch.from_numpy(
                np.concatenate(all_test_target_medians)
            ).float()
            test_asset_stats["_val_target_iqrs"] = torch.from_numpy(
                np.concatenate(all_test_target_iqrs)
            ).float()

        test_loader = IndexedWindowBatchLoader(
            test_sources, window_size=config["window_size"],
            batch_size=config["batch_size"], shuffle=False,
        )

        # Retrain (asset_stats has val split per-sample stats)
        torch.manual_seed(self.seed)
        metrics, model = _train_on_fold_standalone(
            config, train_loader, val_loader, asset_stats,
            str(self.device), self.scaler, self.seed,
        )

        # Evaluate on test
        from src.training.core import evaluate_model
        test_loader_3d = _Reshape3DLoader(test_loader, config["window_size"], test_F)
        test_config = config.copy()
        test_config["threshold_sweep"] = []
        test_config["trade_threshold"] = selected_threshold
        test_metrics = evaluate_model(
            model, test_loader_3d, str(self.device), test_asset_stats, test_config,
        )
        test_metrics["strategy_threshold"] = test_config["trade_threshold"]
        test_metrics["threshold_selected_on_inner_validation"] = True

        # Held-out density diagnostics and train-only linear/constant baselines.
        from src.utils.general import compute_metrics, compute_threshold_sweep

        def _pfp_arrays(loader):
            means, variances, scales, targets = [], [], [], []
            df = None
            model.eval()
            with torch.inference_mode():
                for flat_x, target in loader:
                    x3 = flat_x.reshape(-1, train_W, train_F).to(self.device)
                    pfp = model.predict_with_pfp(x3)
                    means.append(pfp["mean"].detach().cpu().numpy().reshape(-1))
                    variances.append(pfp["total_var"].detach().cpu().numpy().reshape(-1))
                    scales.append(pfp["student_t_scale"].detach().cpu().numpy().reshape(-1))
                    targets.append(target.numpy().reshape(-1))
                    df = float(pfp["student_t_df"].detach().cpu())
            return (
                np.concatenate(means), np.concatenate(variances),
                np.concatenate(scales), np.concatenate(targets), df,
            )

        bnn_mean_n, bnn_var_n, bnn_scale_n, test_target_n, bnn_df = _pfp_arrays(test_loader)
        target_median = np.concatenate(all_test_target_medians)
        target_iqr = np.concatenate(all_test_target_iqrs)
        test_target_raw = test_target_n * target_iqr + target_median
        bnn_mean_raw = bnn_mean_n * target_iqr + target_median
        bnn_var_raw = np.maximum(bnn_var_n * target_iqr**2, 1e-12)
        bnn_scale_raw = np.maximum(bnn_scale_n * np.abs(target_iqr), 1e-12)
        from scipy.special import gammaln
        residual2 = ((test_target_raw - bnn_mean_raw) / bnn_scale_raw) ** 2
        bnn_nll = np.mean(
            gammaln(bnn_df / 2.0) - gammaln((bnn_df + 1.0) / 2.0)
            + 0.5 * np.log(bnn_df * np.pi) + np.log(bnn_scale_raw)
            + 0.5 * (bnn_df + 1.0) * np.log1p(residual2 / bnn_df)
        )
        from scipy.stats import kstest, t as scipy_t
        standardized = (test_target_raw - bnn_mean_raw) / bnn_scale_raw
        pit = scipy_t.cdf(standardized, df=bnn_df)

        feature_dim = train_W * train_F
        sum_x = np.zeros(feature_dim, dtype=np.float64)
        sum_y = 0.0
        for flat_x, target in train_loader:
            sum_x += flat_x.numpy().astype(np.float64, copy=False).sum(axis=0)
            sum_y += float(target.double().sum())
        ridge_x_mean = sum_x / train_n
        ridge_y_mean = sum_y / train_n
        gram = np.eye(feature_dim, dtype=np.float64)
        cross = np.zeros(feature_dim, dtype=np.float64)
        for flat_x, target in train_loader:
            centered_x = flat_x.numpy().astype(np.float64, copy=False) - ridge_x_mean
            centered_y = target.numpy().astype(np.float64, copy=False) - ridge_y_mean
            gram += centered_x.T @ centered_x
            cross += centered_x.T @ centered_y
        ridge_coef = np.linalg.solve(gram, cross)

        def _ridge_predict(loader):
            predictions, targets = [], []
            for flat_x, target in loader:
                matrix = flat_x.numpy().astype(np.float64, copy=False)
                predictions.append((matrix - ridge_x_mean) @ ridge_coef + ridge_y_mean)
                targets.append(target.numpy())
            return np.concatenate(predictions), np.concatenate(targets)

        ridge_val_n, val_y = _ridge_predict(val_loader)
        ridge_test_n, ridge_test_target = _ridge_predict(test_loader)
        if not np.array_equal(ridge_test_target, test_target_n):
            raise RuntimeError("held-out loader order changed between evaluations")
        ridge_sweep = compute_threshold_sweep(
            ridge_val_n, val_y, config.get("threshold_sweep", [0.0]),
            target_medians=val_medians,
            target_iqrs=val_iqrs, fee_bps=config.get("fee_bps", 0.0),
        )
        ridge_threshold = ridge_sweep["best_threshold"]
        ridge_metrics = compute_metrics(
            ridge_test_n, test_target_n, target_medians=target_median,
            target_iqrs=target_iqr, fee_bps=config.get("fee_bps", 0.0),
            trade_threshold=ridge_threshold,
        )
        ridge_raw = ridge_test_n * target_iqr + target_median

        constant_raw = float(ridge_y_mean * train_target_iqr + train_target_median)
        constant_pred = np.full_like(test_target_raw, constant_raw)
        raw_squared_error = 0.0
        for _, target in train_loader:
            raw = target.numpy() * train_target_iqr + train_target_median
            raw_squared_error += float(np.square(raw - constant_raw).sum())
        constant_var = max(raw_squared_error / train_n, 1e-12)
        constant_nll = 0.5 * np.mean(
            np.log(2.0 * np.pi * constant_var)
            + (test_target_raw - constant_raw) ** 2 / constant_var
        )
        ridge_var = max(float(np.var(
            val_y * val_iqrs + val_medians
            - (ridge_val_n * val_iqrs + val_medians)
        )), 1e-12)
        ridge_nll = 0.5 * np.mean(
            np.log(2.0 * np.pi * ridge_var)
            + (test_target_raw - ridge_raw) ** 2 / ridge_var
        )
        block_size = max(1, math.ceil(1440 / config["window_size"]))
        test_metrics["density_nll"] = float(bnn_nll)
        test_metrics["density_calibration"] = {
            "standardized_residual_mean": float(standardized.mean()),
            "standardized_residual_std": float(standardized.std()),
            "pit_mean": float(pit.mean()),
            "pit_ks_statistic": float(kstest(pit, "uniform").statistic),
            "pit_ks_pvalue": float(kstest(pit, "uniform").pvalue),
            "student_t_df": float(bnn_df),
        }
        test_metrics["baselines"] = {
            "constant_train_mean": {
                "mse": float(np.mean((test_target_raw - constant_pred) ** 2)),
                "density_nll": float(constant_nll),
            },
            "ridge": {
                "mse": float(np.mean((test_target_raw - ridge_raw) ** 2)),
                "density_nll": float(ridge_nll),
                "strategy_net_return": ridge_metrics["strategy_net_return"],
                "directional_accuracy": ridge_metrics["directional_accuracy"],
                "threshold": float(ridge_threshold),
            },
        }
        test_metrics["paired_block_ci"] = {
            "mse_bnn_minus_constant": _paired_block_ci(
                (test_target_raw - bnn_mean_raw) ** 2
                - (test_target_raw - constant_pred) ** 2,
                block_size, seed=self.seed,
            ),
            "mse_bnn_minus_ridge": _paired_block_ci(
                (test_target_raw - bnn_mean_raw) ** 2
                - (test_target_raw - ridge_raw) ** 2,
                block_size, seed=self.seed,
            ),
        }

        # Uncertainty coverage on test
        uncertainty_metrics = None
        if self.activation == "npn":
            unc_result = _evaluate_coverage_standalone(
                model, [(train_loader, test_loader, test_asset_stats)],
                str(self.device),
            )
            if unc_result is not None:
                uncertainty_metrics = unc_result
                self.logger.info(
                    "Held-out uncertainty: CRPS=%.4f cov1sigma=%.3f cov2sigma=%.3f",
                    unc_result["crps"], unc_result["coverage_1sigma"],
                    unc_result["coverage_2sigma"],
                )

        # Check rejection gate on test
        rejected, reason = self._metrics_rejected(test_metrics)
        test_passed_gate = not rejected
        if rejected:
            self.logger.error("Held-out test metrics rejected: %s.", reason)
        else:
            self.logger.info(
                "Held-out test: corr=%.4f dir=%.4f net_return=%.6f val_loss=%.4f",
                test_metrics.get("main_correlation", 0.0),
                test_metrics.get("directional_accuracy", 0.0),
                test_metrics.get("strategy_net_return", 0.0),
                test_metrics.get("val_loss", 0.0),
            )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return test_metrics, uncertainty_metrics

    # ------------------------------------------------------------------ #
    # Run CMA loop
    # ------------------------------------------------------------------ #

    def optimize(self, output_dir="results/cma_optimization", resume_state=None):
        # Workers import this module under the spawn start method but never use
        # CMA itself.  Keep its comparatively expensive scipy/matplotlib import
        # in the coordinator process only.
        import cma

        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if resume_state is not None:
            if resume_state.get("state_version") != 2:
                raise ValueError(
                    "legacy CMA state predates the current transformed search "
                    "space; restart optimization"
                )
            saved_names = resume_state.get("param_names")
            saved_mode = resume_state.get("target_mode")
            state_dimension = int(getattr(resume_state["es"], "N", -1))
            if saved_mode is not None and saved_mode != self.target_mode:
                raise ValueError(
                    f"CMA state target_mode={saved_mode!r} cannot resume "
                    f"target_mode={self.target_mode!r}"
                )
            if ((saved_names is not None and list(saved_names) != self.param_names)
                    or state_dimension != len(self.param_names)):
                raise ValueError(
                    "CMA state parameterization is incompatible with the current "
                    f"search space (saved={saved_names or state_dimension}, "
                    f"current={self.param_names}); restart optimization"
                )
            es = resume_state["es"]
            gen = resume_state["gen"]
            stale = resume_state["stale"]
            prev_overall_best = resume_state["prev_overall_best"]
            self.best_fitness = resume_state["best_fitness"]
            self.best_params = resume_state["best_params"]
            self.best_config = resume_state["best_config"]
            self.best_metrics = resume_state["best_metrics"]
            self.best_entry = resume_state.get("best_entry")
            self.evaluation_count = resume_state["evaluation_count"]
            if resume_state.get("numpy_rng_state") is not None:
                np.random.set_state(resume_state["numpy_rng_state"])
            if resume_state.get("torch_rng_state") is not None:
                torch.random.set_rng_state(resume_state["torch_rng_state"])
            self.logger.info(
                "CMA-ES RESUMED from gen %d, best=%.4f, %d evals so far",
                gen, self.best_fitness, self.evaluation_count,
            )
        else:
            es = cma.CMAEvolutionStrategy(
                self.x0,
                self.sigma0,
                {
                    "popsize": self.population,
                    "maxiter": self.generations,
                    "bounds": [0, 1],
                    "seed": self.seed,
                    "verbose": 1,
                },
            )
            gen = 0
            stale = 0
            prev_overall_best = -float("inf")

        self.logger.info(
            f"CMA-ES: {self.generations} generations, pop={self.population}, "
            f"device={self.device}, n_workers={self.n_workers}, "
            f"n_folds={self.n_folds}, held_out_frac={self.held_out_frac}"
        )

        self._maybe_start_executor()

        start_time = time.time()

        try:
            while not es.stop():
                gen += 1
                t0 = time.time()
                solutions = es.ask()
                fitnesses = self._eval_generation(solutions)
                es.tell(solutions, fitnesses)

                best_gen = -min(fitnesses)
                dt = time.time() - t0
                self._generation_timings.append(float(dt))
                self.logger.info(
                    "Gen %d/%d: best_gen=%.4f overall_best=%.4f (%.1fs)",
                    gen, self.generations, best_gen, self.best_fitness, dt,
                )

                if self.best_fitness > prev_overall_best + 1e-4:
                    prev_overall_best = self.best_fitness
                    stale = 0
                else:
                    stale += 1

                # Save CMA state after every generation for resume
                serialization_started = time.perf_counter()
                self._save_cma_state(es, gen, stale, prev_overall_best)
                self._serialization_seconds += time.perf_counter() - serialization_started

                if stale >= 6:
                    self.logger.info(
                        "Early stopping: %d generations without improvement", stale,
                    )
                    break
        finally:
            self._shutdown_executor()

        total_time = time.time() - start_time
        performance = self._performance_report(total_time)

        # Held-out test evaluation
        test_metrics = None
        test_passed_gate = False
        uncertainty_metrics = None
        if self.best_config is not None:
            test_metrics, uncertainty_metrics = self._evaluate_held_out(self.best_config)
            if test_metrics is not None:
                rejected, reason = self._metrics_rejected(test_metrics)
                test_passed_gate = not rejected

        if self.best_params is not None:
            best_config = self.best_config or self._params_to_config(self.best_params)
            best_params_dict = dict(
                zip(self.param_names, self.best_params.tolist())
            )
        else:
            best_config = None
            best_params_dict = None

        final_results = {
            "best_fitness": self.best_fitness,
            "best_params": best_params_dict,
            "best_parameters": best_config,
            "best_config": best_config,
            "best_metrics": self.best_metrics,
            "best_entry": self.best_entry,
            "test_metrics": test_metrics,
            "test_passed_gate": test_passed_gate,
            "uncertainty_metrics": uncertainty_metrics,
            "total_evaluations": self.evaluation_count,
            "total_time": total_time,
            "performance": performance,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "output_dir": output_dir,
            "asset_files": self.asset_files,
            "market_selection": {
                "exchange": self.exchange, "symbol": self.symbol,
                "max_rows": self.max_rows,
            },
            "n_folds": self.n_folds,
            "fold_std_penalty": FOLD_STD_PENALTY,
            "held_out_frac": self.held_out_frac,
            "candidate_epochs": self.candidate_epochs,
            "data_manifest": self.data_manifest,
            "all_results": list(self.results_log),
        }

        _atomic_json_write(
            final_results, os.path.join(output_dir, "optimization_results.json"),
        )
        self.logger.info("Results saved to %s", output_dir)

        return final_results

    def evaluate_config(self, config_path, output_dir="results/cma_evaluate_config"):
        """Single-split evaluation (no walk-forward) for a saved config."""
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        raw_config = self._read_config_file(config_path)
        config = merge_configs(get_default_config(), raw_config)
        config["activation"] = config.get("activation", self.activation)
        config["target_mode"] = config.get("target_mode", self.target_mode)
        if config["target_mode"] == "delayed_reward":
            config["allow_discounted_return_target"] = True
        config = validate_config(config)

        self.evaluation_count = 1
        self._set_eval_seed()
        from src.data_preparation import prepare_tensors
        fold_started = time.perf_counter()
        train_tensors, val_tensors, asset_stats = prepare_tensors(
            preloaded_data=self.preloaded_data, config=config
        )
        train_loader, val_loader = _evaluation_loaders(
            train_tensors, val_tensors, config["batch_size"]
        )
        self.phase_timings["fold_preparation_seconds"] = time.perf_counter() - fold_started
        result, model, training_timing = _train_on_fold_standalone(
            config, train_loader, val_loader, asset_stats,
            str(self.device), self.scaler, self.seed, return_timing=True,
        )
        del model
        self.phase_timings.update(training_timing)
        metrics = result
        fitness = score_metrics(metrics, config.get("target_mode"))
        evaluation = {
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config_path": config_path,
            "config": config,
            "fitness": fitness,
            "metrics": metrics,
            "asset_files": self.asset_files,
            "seed": self.seed,
        }
        serialization_started = time.perf_counter()
        _atomic_json_write(evaluation, os.path.join(output_dir, "evaluation.json"))
        self.phase_timings["evaluation_serialization_seconds"] = time.perf_counter() - serialization_started
        return evaluation

    def evaluate_config_production(self, config_path, output_dir):
        """Evaluate a fixed config with production walk-forward and held-out paths."""
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        raw_config = self._read_config_file(config_path)
        config = merge_configs(get_default_config(), raw_config)
        normalized = self._config_to_normalized_params(config)
        _set_worker_preloaded_data(self.preloaded_data, self.n_folds, reset_cache=True)

        candidate_started = time.perf_counter()
        result = _eval_candidate_standalone(self._build_payload(normalized, 1))
        self.phase_timings["walk_forward_candidate_seconds"] = (
            time.perf_counter() - candidate_started
        )
        if result.get("error"):
            raise RuntimeError(result["error"])
        rejected = bool(result.get("rejected"))
        test_metrics = uncertainty_metrics = None
        if not rejected:
            self.best_metrics = result
            held_out_started = time.perf_counter()
            test_metrics, uncertainty_metrics = self._evaluate_held_out(result["config"])
            self.phase_timings["held_out_retrain_evaluation_seconds"] = (
                time.perf_counter() - held_out_started
            )
            if test_metrics is None:
                raise RuntimeError("fixed candidate produced no held-out evaluation")
        walk_forward_metrics = {
            key: value for key, value in result.items()
            if key not in {"timing", "config"}
        }
        evaluation = {
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config_path": config_path, "config": result["config"],
            "fitness": result["fitness"],
            "outcome": {
                "status": "rejected" if rejected else "accepted",
                "reject_reason": result.get("reject_reason", ""),
            },
            "metrics": {
                "walk_forward": walk_forward_metrics,
                "held_out": test_metrics,
                "held_out_uncertainty": uncertainty_metrics,
            },
            "asset_files": self.asset_files, "seed": self.seed,
            "n_folds": self.n_folds, "held_out_frac": self.held_out_frac,
            "data_manifest": self.data_manifest,
            "execution": {
                "requested_workers": self._n_workers_request,
                "effective_workers": self.n_workers,
                "candidate_worker_processes": 0,
                "note": "A single fixed candidate runs in the profiling child process.",
            },
        }
        serialization_started = time.perf_counter()
        _atomic_json_write(evaluation, os.path.join(output_dir, "evaluation.json"))
        self.phase_timings["evaluation_serialization_seconds"] = time.perf_counter() - serialization_started
        return evaluation


def run_cma_optimization(
    asset_files,
    generations=50,
    population=40,
    output_dir="results/cma_optimization",
    target_mode="delayed_reward",
    activation="npn",
    seed=42,
    start_config=None,
    evaluate_config=None,
    evaluate_config_production=None,
    n_folds=N_FOLDS,
    n_seeds=1,
    held_out_frac=0.10,
    n_workers="auto",
    resume_state=None,
    exchange=None,
    symbol=None,
    max_rows=150000,
    candidate_epochs=50,
    device="auto",
    profile=False,
):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_output_dir = os.path.join(output_dir, f"cma_opt_{timestamp}")

    profiler = cProfile.Profile() if profile else None
    if profiler is not None:
        profiler.enable()
    optimizer_started = time.perf_counter()
    optimizer = CMAOptimizer(
        asset_files=asset_files,
        generations=generations,
        population=population,
        target_mode=target_mode,
        activation=activation,
        seed=seed,
        start_config=start_config,
        n_folds=n_folds,
        n_seeds=n_seeds,
        held_out_frac=held_out_frac,
        n_workers=n_workers,
        exchange=exchange,
        symbol=symbol,
        max_rows=max_rows,
        candidate_epochs=candidate_epochs,
        device=device,
    )
    optimizer.phase_timings["optimizer_construction_seconds"] = time.perf_counter() - optimizer_started
    try:
        if evaluate_config_production:
            result = optimizer.evaluate_config_production(
                evaluate_config_production, full_output_dir,
            )
        elif evaluate_config:
            result = optimizer.evaluate_config(evaluate_config, full_output_dir)
        else:
            result = optimizer.optimize(full_output_dir, resume_state=resume_state)
    finally:
        if profiler is not None:
            profiler.disable()
            profile_scope_wall_seconds = time.perf_counter() - optimizer_started
    if profiler is not None:
        profile_path = os.path.join(full_output_dir, "cma_profile.prof")
        profiler.dump_stats(profile_path)
        profile_report = {
            "profile_path": profile_path,
            "scope": (
                "optimizer construction, data preparation, training, validation, "
                "and evaluation serialization; process startup is measured by the harness"
            ),
            "top_cumulative": _profile_summary(profiler),
            "profile_scope_wall_seconds": profile_scope_wall_seconds,
            "cprofile_total_function_seconds": pstats.Stats(profiler).total_tt,
            "phases": optimizer.phase_timings,
        }
        _atomic_json_write(
            profile_report, os.path.join(full_output_dir, "cma_profile.json")
        )
        result["profile"] = profile_report
    return result


def main():
    import argparse

    if os.environ.get("DELAYED_REWARDS_DETERMINISTIC_PROFILE") == "1":
        _configure_worker_threads()
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = False

    parser = argparse.ArgumentParser(
        description="CMA-ES optimization for BNN hyperparameters"
    )
    parser.add_argument(
        "--assets", required=True, help="Comma-separated asset file paths"
    )
    parser.add_argument(
        "--generations", type=int, default=50,
        help="Number of generations (default: 50)",
    )
    parser.add_argument(
        "--population", type=int, default=40,
        help="Population size (default: 40)",
    )
    parser.add_argument(
        "--output-dir", default="results/cma_optimization",
        help="Base output directory",
    )
    parser.add_argument(
        "--target-mode", choices=["delayed_reward", "forward_return"],
        default="delayed_reward", help="Training target construction",
    )
    parser.add_argument(
        "--activation", choices=["npn"],
        default="npn", help="Hidden activation function",
    )
    parser.add_argument("--seed", type=int, default=42, help="CMA/training seed")
    parser.add_argument(
        "--start-config",
        help="JSON config/checkpoint to use as CMA initial point",
    )
    parser.add_argument(
        "--evaluate-config",
        help="JSON config/checkpoint to train/evaluate once without CMA",
    )
    parser.add_argument(
        "--evaluate-config-production",
        help="Profile one config with walk-forward folds and final held-out evaluation",
    )
    parser.add_argument(
        "--n-folds", type=int, default=N_FOLDS,
        help=f"Walk-forward CV folds (default: {N_FOLDS})",
    )
    parser.add_argument(
        "--n-seeds", type=int, default=1,
        help="Number of seeds for multi-seed fitness averaging (default: 1)",
    )
    parser.add_argument(
        "--resume", type=str, default=None, metavar="PKL_PATH",
        help="Resume from a pickled CMA state file (cma_state.pkl)",
    )
    parser.add_argument(
        "--n-workers", default="auto",
        help="Candidate processes: positive integer or auto (default: auto)",
    )
    parser.add_argument(
        "--held-out-frac", type=float, default=0.10,
        help="Fraction of data held out for final test evaluation (default: 0.10)",
    )
    parser.add_argument("--exchange", default=None, help="Select one exchange stream")
    parser.add_argument("--symbol", default=None, help="Select one symbol stream")
    parser.add_argument(
        "--max-rows", type=optional_positive_int, default=150000,
        help="Use the most recent N selected rows; all, none, or 0 uses all rows",
    )
    parser.add_argument("--candidate-epochs", type=int, default=50,
                        help="Training epochs per CMA candidate/fold")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
        help="Candidate device; multiprocessing is supported on CPU only",
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Write cProfile and measured default-budget scaling reports",
    )

    args = parser.parse_args()

    asset_files = [f.strip() for f in args.assets.split(",")]

    resume_state = None
    if args.resume:
        resume_state = CMAOptimizer._load_cma_state(args.resume)

    result = run_cma_optimization(
        asset_files=asset_files,
        generations=args.generations,
        population=args.population,
        output_dir=args.output_dir,
        target_mode=args.target_mode,
        activation=args.activation,
        seed=args.seed,
        start_config=args.start_config,
        evaluate_config=args.evaluate_config,
        evaluate_config_production=args.evaluate_config_production,
        n_folds=args.n_folds,
        n_seeds=args.n_seeds,
        held_out_frac=args.held_out_frac,
        n_workers=args.n_workers,
        resume_state=resume_state,
        exchange=args.exchange,
        symbol=args.symbol,
        max_rows=args.max_rows,
        candidate_epochs=args.candidate_epochs,
        device=args.device,
        profile=args.profile,
    )
    performance = result.get("performance")
    if performance:
        projected = performance["projected_default_search_seconds"]
        projected_text = f"{projected:.1f}s" if projected is not None else "unavailable"
        print(
            "CMA performance: "
            f"{performance['candidates_per_second']:.3f} candidates/s, "
            f"projected default search {projected_text}, "
            f"objective hash {performance['objective_trace_sha256']}"
        )


if __name__ == "__main__":
    main()
