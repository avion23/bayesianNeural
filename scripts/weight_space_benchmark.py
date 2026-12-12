#!/usr/bin/env python3
"""Benchmark weight-space compiled BNNs against Adam VI on identical chronological splits.

Compares up to five arms on a single dataset/config:
  1. ``WSP-0``: zero-shot domain-prior compiled weights (``compile_domain_prior_weights``)
  2. ``WSP-1``: analytical closed-form compiled weights (``compile_analytical_weights``)
  3. ``Learned``: full Adam VI training (``train_model``)
  4. ``WSP-1 + 5-epoch Fine-Tune``: Adam VI initialized from ``WSP-1`` weights
  5. ``Learned + WSP-Patch``: validation-only patching (``patch_model_weights``)

If ``bayesian_neural.core.weight_space`` is not yet present in the checkout, the
script runs the ``Learned`` baseline cleanly, records the forensic weight audit,
and marks the WSP arms as skipped so the harness can still be verified standalone.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import inspect
import json
import math
import os
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from bayesian_neural.core import (  # noqa: E402
    BayesianLinear,
    BayesianReturnModel,
    ModelConfig,
    RunConfig,
    override_config,
)
from bayesian_neural.engine import (  # noqa: E402
    BayesianPredictor,
    EvaluationResult,
    PredictionArrays,
    TrainingResult,
    clone_state_dict,
    evaluate_predictions,
    evaluate_variance_calibration,
    kl_weight_for_epoch,
    load_checkpoint_payload,
    lr_for_epoch,
    predict_split,
    resolve_device,
    save_checkpoint,
    train_epoch,
    train_model,
)
from bayesian_neural.engine.training import (  # noqa: E402
    _EB_BURNIN_EPOCHS,
    _optimizer,
    _score_selection_on_device,
)
from bayesian_neural.market import (  # noqa: E402
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    fit_har_rv,
    fit_unconditional_gaussian,
    infer_interval_ns,
    prepare_data,
    read_parquet,
    static_feature_names_for_config,
    window_feature_names_for_config,
)
from bayesian_neural.market.baseline import (  # noqa: E402
    harq_bv_jump_feature_names,
    harq_bv_jump_features,
)

_SNR_ACTIVE_THRESHOLD = 1.0
_DEFAULT_FINETUNE_EPOCHS = 5


def _load_weight_space_module() -> Any | None:
    """Lazily import ``bayesian_neural.core.weight_space`` if available."""
    try:
        from bayesian_neural.core import weight_space  # type: ignore[attr-defined]

        return weight_space
    except ImportError:
        return None


def load_market_series(
    data_path: Path,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
) -> MarketSeries:
    """Load OHLCV market data from Parquet or CSV."""
    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        return read_parquet(data_path, exchange=exchange, symbol=symbol)
    if suffix == ".csv":
        frame = pl.read_csv(data_path, try_parse_dates=True)
        ts = next(
            c for c in ("timestamp_ns", "timestamp", "time", "open_time") if c in frame.columns
        )
        if frame[ts].dtype == pl.String:
            frame = frame.with_columns(pl.col(ts).str.to_datetime(time_unit="us"))
        cols = (ts, "open", "high", "low", "close", "volume")
        return MarketSeries.from_mapping({c: frame[c].to_numpy() for c in cols})
    raise ValueError(f"unsupported data format: {data_path}")


def _split_tensors(
    data: PreparedData,
    split_name: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    split = getattr(data, split_name)
    win = torch.from_numpy(data.normalizer.normalize_inputs(split.inputs))
    assert split.static_inputs is not None
    static = (
        torch.from_numpy(data.normalizer.normalize_static(split.static_inputs))
        if split.static_inputs.shape[1] > 0
        else None
    )
    target = torch.from_numpy(data.normalizer.normalize_targets(split.targets))
    return win, static, target


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    res = spearmanr(x, y)
    return float(np.nan_to_num(res[0], nan=0.0))


def _r2_score(target: np.ndarray, prediction: np.ndarray) -> float:
    centered = target - np.mean(target)
    ss_tot = float(np.sum(centered * centered))
    if ss_tot <= 1e-24:
        return 0.0
    ss_res = float(np.sum((target - prediction) ** 2))
    return float(1.0 - ss_res / ss_tot)


def _snr_param_counts(model: BayesianReturnModel) -> dict[str, int]:
    """Count total, active (|mu|/sigma >= 1), and pruned (|mu|/sigma < 1) weights."""
    active_weights = 0
    pruned_weights = 0
    active_all = 0
    pruned_all = 0
    with torch.no_grad():
        for layer in model._all_bayesian_layers():
            w_std, b_std = layer.posterior_std()
            w_snr = layer.weight_mu.abs() / w_std
            b_snr = layer.bias_mu.abs() / b_std
            w_act = int((w_snr >= _SNR_ACTIVE_THRESHOLD).sum().item())
            w_tot = int(w_snr.numel())
            b_act = int((b_snr >= _SNR_ACTIVE_THRESHOLD).sum().item())
            b_tot = int(b_snr.numel())
            active_weights += w_act
            pruned_weights += w_tot - w_act
            active_all += w_act + b_act
            pruned_all += (w_tot - w_act) + (b_tot - b_act)
    return {
        "total_model_parameters": int(model.count_parameters()),
        "total_bayesian_weights": active_weights + pruned_weights,
        "active_weight_count": active_weights,
        "pruned_weight_count": pruned_weights,
        "active_param_count": active_all,
        "pruned_param_count": pruned_all,
    }


def _svd_stats(weight_mu: torch.Tensor) -> dict[str, Any]:
    """Compute effective SVD ranks, participation ratio, and spectral energy stats."""
    mat = weight_mu.detach().to(device="cpu", dtype=torch.float64)
    s = torch.linalg.svdvals(mat).numpy()
    s_pos = s[s > 1e-12]
    if s_pos.size == 0:
        return {
            "shape": list(weight_mu.shape),
            "max_rank": int(min(weight_mu.shape)),
            "shannon_effective_rank": 0.0,
            "participation_ratio": 0.0,
            "rank_95_energy": 0,
            "rank_99_energy": 0,
            "condition_number": None,
            "top_singular_values": [float(v) for v in s[:16]],
        }
    p = s_pos / np.sum(s_pos)
    shannon_rank = float(np.exp(-np.sum(p * np.log(p))))
    energy = s * s
    total_energy = float(np.sum(energy))
    participation_ratio = float(
        (total_energy * total_energy) / max(float(np.sum(energy * energy)), 1e-30)
    )
    cum_energy = np.cumsum(energy) / max(total_energy, 1e-30)
    rank_95 = int(np.searchsorted(cum_energy, 0.95) + 1)
    rank_99 = int(np.searchsorted(cum_energy, 0.99) + 1)
    cond = float(s[0] / s[-1]) if s[-1] > 1e-12 else None
    return {
        "shape": [int(weight_mu.shape[0]), int(weight_mu.shape[1])],
        "max_rank": int(min(weight_mu.shape)),
        "shannon_effective_rank": shannon_rank,
        "participation_ratio": participation_ratio,
        "rank_95_energy": min(rank_95, int(s.size)),
        "rank_99_energy": min(rank_99, int(s.size)),
        "condition_number": cond,
        "top_singular_values": [float(v) for v in s[:16]],
    }


def _layer_kl_parts(layer: BayesianLinear) -> tuple[float, float, float]:
    """Return (total_kl, weight_kl, bias_kl) without mutating layer caches."""
    with torch.no_grad():
        w_std, b_std = layer.posterior_std()
        w_var = w_std.square()
        b_var = b_std.square()
        w_mean = (
            layer.weight_mu - layer.weight_prior_mean
            if layer.weight_prior_mean is not None
            else layer.weight_mu
        )
        kl_w = float(
            (
                0.5
                * (
                    layer._log_prior_var
                    - 2.0 * torch.log(w_std)
                    + (w_var + w_mean.square()) * layer._inv_prior_var
                    - 1.0
                ).sum()
            ).item()
        )
        kl_b = float(
            (
                0.5
                * (
                    layer._log_bias_prior_var
                    - 2.0 * torch.log(b_std)
                    + (b_var + layer.bias_mu.square()) * layer._inv_bias_prior_var
                    - 1.0
                ).sum()
            ).item()
        )
    return kl_w + kl_b, kl_w, kl_b


def _vov_feature_names(config: RunConfig) -> list[str]:
    dyn = window_feature_names_for_config(config)
    names = [f"vov_{name}" for name in dyn] + [f"max_jump_{name}" for name in dyn]
    if config.resolved_static_features > 0:
        names.extend(["rv_dispersion_std", "rv_slope_abs", "rv_dispersion_max"])
    return names


def _summary_feature_names(
    config: RunConfig,
    static_names: Sequence[str] | None = None,
) -> list[str]:
    dyn = window_feature_names_for_config(config)
    stat = (
        list(static_names) if static_names is not None else static_feature_names_for_config(config)
    )
    names = (
        [f"win_mean_{name}" for name in dyn]
        + [f"win_log_rms_{name}" for name in dyn]
        + [f"win_latest_{name}" for name in dyn]
    )
    if stat:
        names.extend([f"static_{name}" for name in stat])
        names.extend([f"static_log_rms_{name}" for name in stat])
    return names


def forensic_weight_audit(
    model: BayesianReturnModel,
    config: RunConfig,
    data: PreparedData | None = None,
    *,
    static_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Perform a raw weight-space forensic audit of every layer in ``model``."""
    was_training = model.training
    model.eval()
    try:
        named_layers: list[tuple[str, BayesianLinear]] = [
            (f"bnn_layers.{idx}", layer)  # type: ignore[misc]
            for idx, layer in enumerate(model.bnn_layers)
        ]
        if model.summary_skip is not None:
            named_layers.append(("summary_skip", model.summary_skip))
        if model.vov_head is not None:
            named_layers.append(("vov_head", model.vov_head))

        layers_report: dict[str, Any] = {}
        mlp_weight_sq_sum = 0.0
        mlp_bias_sq_sum = 0.0
        mlp_kl_sum = 0.0
        mlp_param_count = 0

        bnn_count = len(model.bnn_layers)

        with torch.no_grad():
            for idx, (layer_name, layer) in enumerate(named_layers):
                w_mu = layer.weight_mu.detach().cpu()
                b_mu = layer.bias_mu.detach().cpu()
                w_std, b_std = layer.posterior_std()
                w_std = w_std.detach().cpu()
                b_std = b_std.detach().cpu()

                w_snr = (w_mu.abs() / w_std).numpy()
                w_abs = w_mu.abs().numpy()
                total_kl, weight_kl, bias_kl = _layer_kl_parts(layer)

                row_l2 = torch.linalg.vector_norm(w_mu, dim=1).numpy()
                row_max_snr = np.max(w_snr, axis=1)
                row_mean_snr = np.mean(w_snr, axis=1)

                dead_snr_mask = row_max_snr < 1.0
                dead_l2_mask = row_l2 < 1e-2

                outgoing_dead_count: int | None = None
                if layer_name.startswith("bnn_layers.") and idx < bnn_count - 1:
                    next_layer = named_layers[idx + 1][1]
                    next_w_mu = next_layer.weight_mu.detach().cpu()
                    next_w_std, _ = next_layer.posterior_std()
                    next_w_std = next_w_std.detach().cpu()
                    col_l2 = torch.linalg.vector_norm(next_w_mu, dim=0).numpy()
                    col_max_snr = np.max((next_w_mu.abs() / next_w_std).numpy(), axis=0)
                    outgoing_dead_count = int(
                        np.sum(dead_snr_mask | dead_l2_mask | (col_max_snr < 1.0) | (col_l2 < 1e-2))
                    )

                w_frob = float(torch.linalg.matrix_norm(w_mu, ord="fro").item())
                b_l2 = float(torch.linalg.vector_norm(b_mu).item())
                active_w = int(np.sum(w_snr >= 1.0))
                total_w = int(w_snr.size)

                entry: dict[str, Any] = {
                    "shape": [int(w_mu.shape[0]), int(w_mu.shape[1])],
                    "param_count": int(sum(p.numel() for p in layer.parameters())),
                    "prior_std": float(layer.prior_std.item()),
                    "bias_prior_std": float(layer.bias_prior_std),
                    "has_custom_prior_mean": layer.weight_prior_mean is not None,
                    "has_custom_prior_std_map": layer.weight_prior_std_map is not None,
                    "kl_divergence": {
                        "total": total_kl,
                        "weight": weight_kl,
                        "bias": bias_kl,
                    },
                    "norms": {
                        "weight_mu_frobenius": w_frob,
                        "weight_mu_rms": float(torch.sqrt(w_mu.square().mean()).item()),
                        "weight_mu_max_abs": float(np.max(w_abs)),
                        "bias_mu_l2": b_l2,
                        "posterior_weight_std_mean": float(w_std.mean().item()),
                        "posterior_weight_std_min": float(w_std.min().item()),
                        "posterior_weight_std_max": float(w_std.max().item()),
                    },
                    "snr": {
                        "mean": float(np.mean(w_snr)),
                        "median": float(np.median(w_snr)),
                        "p90": float(np.percentile(w_snr, 90)),
                        "p99": float(np.percentile(w_snr, 99)),
                        "max": float(np.max(w_snr)),
                        "frac_lt_1_0": float(np.mean(w_snr < 1.0)),
                        "frac_lt_0_5": float(np.mean(w_snr < 0.5)),
                        "frac_lt_0_1": float(np.mean(w_snr < 0.1)),
                        "frac_abs_mu_lt_1e3": float(np.mean(w_abs < 1e-3)),
                        "active_weights_snr_ge_1": active_w,
                        "low_snr_weights_lt_1": total_w - active_w,
                    },
                    "svd": _svd_stats(w_mu),
                    "neurons": {
                        "out_features": int(w_mu.shape[0]),
                        "dead_by_row_max_snr_lt_1": int(np.sum(dead_snr_mask)),
                        "dead_by_row_l2_lt_1e2": int(np.sum(dead_l2_mask)),
                        "dead_fraction_max_snr_lt_1": float(np.mean(dead_snr_mask)),
                        "dead_combined_in_or_out": outgoing_dead_count,
                        "row_l2_min": float(np.min(row_l2)),
                        "row_l2_median": float(np.median(row_l2)),
                        "row_l2_max": float(np.max(row_l2)),
                        "row_max_snr_min": float(np.min(row_max_snr)),
                        "row_max_snr_median": float(np.median(row_max_snr)),
                        "row_mean_snr_median": float(np.median(row_mean_snr)),
                    },
                }

                if layer_name == "summary_skip":
                    s_names = _summary_feature_names(config, static_names)
                    top_mean_idx = np.argsort(-np.abs(w_mu[0].numpy()))[:10]
                    top_var_idx = np.argsort(-np.abs(w_mu[1].numpy()))[:10]
                    entry["top_mean_weights"] = [
                        {
                            "feature": s_names[i] if i < len(s_names) else f"f_{i}",
                            "mu": float(w_mu[0, i].item()),
                            "std": float(w_std[0, i].item()),
                            "snr": float(w_snr[0, i]),
                        }
                        for i in top_mean_idx
                    ]
                    entry["top_var_weights"] = [
                        {
                            "feature": s_names[i] if i < len(s_names) else f"f_{i}",
                            "mu": float(w_mu[1, i].item()),
                            "std": float(w_std[1, i].item()),
                            "snr": float(w_snr[1, i]),
                        }
                        for i in top_var_idx
                    ]
                    entry["bias_mu"] = [float(v) for v in b_mu.tolist()]
                    entry["bias_std"] = [float(v) for v in b_std.tolist()]

                if layer_name == "vov_head":
                    v_names = _vov_feature_names(config)
                    entry["vov_parameters"] = {
                        "bias_mu": float(b_mu[0].item()),
                        "bias_std": float(b_std[0].item()),
                        "bias_snr": float((b_mu[0].abs() / b_std[0]).item()),
                        "weights": [
                            {
                                "feature": v_names[i] if i < len(v_names) else f"vov_{i}",
                                "mu": float(w_mu[0, i].item()),
                                "std": float(w_std[0, i].item()),
                                "snr": float(w_snr[0, i]),
                            }
                            for i in range(w_mu.shape[1])
                        ],
                    }

                layers_report[layer_name] = entry

                if layer_name.startswith("bnn_layers."):
                    mlp_weight_sq_sum += w_frob * w_frob
                    mlp_bias_sq_sum += b_l2 * b_l2
                    mlp_kl_sum += total_kl
                    mlp_param_count += entry["param_count"]

        skip_entry = layers_report.get("summary_skip")
        vov_entry = layers_report.get("vov_head")
        skip_frob = skip_entry["norms"]["weight_mu_frobenius"] if skip_entry is not None else 0.0
        vov_frob = vov_entry["norms"]["weight_mu_frobenius"] if vov_entry is not None else 0.0
        mlp_frob = math.sqrt(mlp_weight_sq_sum)

        skip_vs_mlp: dict[str, Any] = {
            "mlp_weight_frobenius": mlp_frob,
            "mlp_bias_l2": math.sqrt(mlp_bias_sq_sum),
            "mlp_kl": mlp_kl_sum,
            "mlp_param_count": mlp_param_count,
            "skip_weight_frobenius": skip_frob,
            "skip_kl": (skip_entry["kl_divergence"]["total"] if skip_entry is not None else 0.0),
            "skip_param_count": skip_entry["param_count"] if skip_entry is not None else 0,
            "vov_weight_frobenius": vov_frob,
            "vov_kl": vov_entry["kl_divergence"]["total"] if vov_entry is not None else 0.0,
            "vov_param_count": vov_entry["param_count"] if vov_entry is not None else 0,
            "skip_to_mlp_frobenius_ratio": skip_frob / max(mlp_frob, 1e-12),
        }

        if data is not None:
            with torch.no_grad():
                test_win, test_static, _ = _split_tensors(data, "test")
                max_rows = min(len(test_win), 4096)
                sub_win = test_win[:max_rows]
                sub_static = None if test_static is None else test_static[:max_rows]
                pre = model.precompute_inputs(sub_win, sub_static)

                # Compare MLP-only vs skip-only vs vov-only output variance on test split.
                val = pre.flat_bounded
                var: torch.Tensor | None = None
                last_idx = len(model.bnn_layers) - 1
                for idx, module in enumerate(model.bnn_layers):
                    layer = module  # type: ignore[assignment]
                    val, var = layer.forward_moments(
                        val, var, input_sq=pre.flat_bounded_sq if idx == 0 else None
                    )
                    if idx < last_idx:
                        val, var = model.activation.forward_moments(val, var)
                mlp_mean_out = val[:, 0].detach().cpu().numpy()
                mlp_var_out = val[:, 1].detach().cpu().numpy()
                mlp_epi_out = (
                    var[:, 0].detach().cpu().numpy()
                    if var is not None
                    else np.zeros_like(mlp_mean_out)
                )

                signal_contrib: dict[str, Any] = {
                    "sample_count": int(max_rows),
                    "mlp_mean_head_std": float(np.std(mlp_mean_out)),
                    "mlp_logvar_head_std": float(np.std(mlp_var_out)),
                    "mlp_epistemic_var_mean": float(np.mean(mlp_epi_out)),
                }
                if model.summary_skip is not None and pre.summary_x is not None:
                    skip_mean, skip_var = model.summary_skip.forward_moments(
                        pre.summary_x, None, input_sq=pre.summary_x_sq
                    )
                    sm = skip_mean[:, 0].detach().cpu().numpy()
                    sv = skip_mean[:, 1].detach().cpu().numpy()
                    signal_contrib["skip_mean_head_std"] = float(np.std(sm))
                    signal_contrib["skip_logvar_head_std"] = float(np.std(sv))
                    signal_contrib["skip_epistemic_var_mean"] = float(
                        np.mean(skip_var[:, 0].detach().cpu().numpy())
                    )
                    signal_contrib["skip_vs_mlp_mean_std_ratio"] = float(
                        np.std(sm) / max(float(np.std(mlp_mean_out)), 1e-12)
                    )
                    signal_contrib["mean_head_corr_mlp_vs_skip"] = float(
                        np.nan_to_num(np.corrcoef(mlp_mean_out, sm)[0, 1], nan=0.0)
                    )
                if model.vov_head is not None and pre.vov_x is not None:
                    vov_mean, vov_var = model.vov_head.forward_moments(
                        pre.vov_x, None, input_sq=pre.vov_x_sq
                    )
                    vov_arr = vov_mean.squeeze(-1).detach().cpu().numpy()
                    signal_contrib["vov_logvar_head_std"] = float(np.std(vov_arr))
                    signal_contrib["vov_logvar_mean_offset"] = float(np.mean(vov_arr))
                    signal_contrib["vov_logvar_var_mean"] = float(
                        np.mean(vov_var.squeeze(-1).detach().cpu().numpy())
                    )
                skip_vs_mlp["signal_contribution"] = signal_contrib

        counts = _snr_param_counts(model)
        return {
            "total_kl_divergence": float(model.kl_divergence().item()),
            "counts": counts,
            "skip_vs_mlp": skip_vs_mlp,
            "layers": layers_report,
            "vov_head": (
                layers_report["vov_head"]["vov_parameters"] if "vov_head" in layers_report else None
            ),
        }
    finally:
        model.train(was_training)


def _compute_ood_epistemic_ratios(
    model: BayesianReturnModel,
    test_win: torch.Tensor,
    test_static: torch.Tensor | None,
    test_target: torch.Tensor,
    in_dist_preds: PredictionArrays,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Measure 10x and 20x input shock epistemic std ratios vs in-distribution."""
    in_epi_std = np.sqrt(np.maximum(in_dist_preds.epistemic_variance, 0.0))
    in_tot_std = np.sqrt(np.maximum(in_dist_preds.total_variance, 0.0))
    mean_in_epi = float(np.mean(in_epi_std))
    median_in_epi = float(np.median(in_epi_std))
    mean_in_tot = float(np.mean(in_tot_std))

    # Subsample deterministically if huge so OOD probe stays fast while exact enough,
    # or run full split when <= 8192 rows.
    max_rows = min(len(test_win), 8192)
    win_sub = test_win[:max_rows]
    static_sub = None if test_static is None else test_static[:max_rows]
    target_sub = test_target[:max_rows]
    if max_rows < len(test_win):
        base_preds = predict_split(
            model,
            win_sub,
            target_sub,
            batch_size,
            device,
            static_inputs=static_sub,
        )
        mean_in_epi = float(np.mean(np.sqrt(np.maximum(base_preds.epistemic_variance, 0.0))))
        median_in_epi = float(np.median(np.sqrt(np.maximum(base_preds.epistemic_variance, 0.0))))
        mean_in_tot = float(np.mean(np.sqrt(np.maximum(base_preds.total_variance, 0.0))))

    result: dict[str, float] = {}
    for scale in (10.0, 20.0):
        scaled_win = win_sub * scale
        scaled_static = None if static_sub is None else static_sub * scale
        ood_preds = predict_split(
            model,
            scaled_win,
            target_sub,
            batch_size,
            device,
            static_inputs=scaled_static,
        )
        ood_epi_std = np.sqrt(np.maximum(ood_preds.epistemic_variance, 0.0))
        ood_tot_std = np.sqrt(np.maximum(ood_preds.total_variance, 0.0))
        tag = f"{int(scale)}x"
        result[f"ood_epistemic_std_mean_{tag}"] = float(np.mean(ood_epi_std))
        result[f"ood_epistemic_std_ratio_{tag}"] = float(
            np.mean(ood_epi_std) / max(mean_in_epi, 1e-12)
        )
        result[f"ood_epistemic_std_median_ratio_{tag}"] = float(
            np.median(ood_epi_std) / max(median_in_epi, 1e-12)
        )
        result[f"ood_total_std_ratio_{tag}"] = float(np.mean(ood_tot_std) / max(mean_in_tot, 1e-12))
    return result


def _call_with_signature_adapter(
    fn: Callable[..., Any],
    candidates: Mapping[str, Any],
) -> Any:
    """Invoke ``fn`` by matching parameter names against ``candidates``."""
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    positional: list[Any] = []
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in candidates:
            val = candidates[name]
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(val)
            else:
                kwargs[name] = val
        elif param.default is inspect.Parameter.empty:
            raise TypeError(
                f"Cannot bind required parameter {name!r} for {fn.__name__}; "
                f"available={sorted(candidates.keys())}"
            )
    if accepts_var_kw:
        for key, val in candidates.items():
            if key not in kwargs and val is not None:
                kwargs[key] = val
    return fn(*positional, **kwargs)


def _extract_model_from_wsp_result(
    result: Any,
    fallback_model: BayesianReturnModel | None = None,
) -> tuple[BayesianReturnModel, dict[str, Any] | None]:
    """Unpack a model (or state_dict / result object / tuple) returned by weight_space APIs."""
    if (
        isinstance(result, tuple)
        and len(result) >= 1
        and isinstance(result[0], BayesianReturnModel)
    ):
        meta = {"report": _to_jsonable(result[1])} if len(result) > 1 else None
        return result[0], meta
    if isinstance(result, BayesianReturnModel):
        return result, None
    if isinstance(result, dict):
        if fallback_model is None:
            raise ValueError("weight_space returned a dict without a base model")
        if "model" in result and isinstance(result["model"], BayesianReturnModel):
            meta = {k: v for k, v in result.items() if k != "model"}
            return result["model"], meta
        if all(isinstance(v, torch.Tensor) for v in result.values()):
            model_copy = copy.deepcopy(fallback_model)
            model_copy.load_state_dict(result, strict=True)
            return model_copy, None
    if hasattr(result, "model") and isinstance(result.model, BayesianReturnModel):
        meta = (
            _to_jsonable(dataclasses.asdict(result))
            if dataclasses.is_dataclass(result) and not isinstance(result, type)
            else (
                result.to_dict()
                if hasattr(result, "to_dict")
                else (dict(vars(result)) if hasattr(result, "__dict__") else None)
            )
        )
        if isinstance(meta, dict):
            meta.pop("model", None)
        return result.model, meta
    if hasattr(result, "state_dict") and isinstance(result.state_dict, Mapping):
        if fallback_model is None:
            raise ValueError("weight_space returned state_dict without a base model")
        model_copy = copy.deepcopy(fallback_model)
        model_copy.load_state_dict(result.state_dict, strict=True)
        return model_copy, None
    if result is None and fallback_model is not None:
        return fallback_model, None
    raise TypeError(f"Unsupported weight_space return value: {type(result)!r}")


def _to_jsonable(value: Any) -> Any:
    """Convert tensors, numpy scalars/arrays, and dataclasses into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, np.generic):
        return _to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return [_to_jsonable(v) for v in value.tolist()]
    if isinstance(value, torch.Tensor):
        return _to_jsonable(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        return _to_jsonable(value.to_dict())
    if hasattr(value, "__dict__"):
        return _to_jsonable(vars(value))
    return str(value)


def _compute_audit_diff(
    arm_audit: Mapping[str, Any],
    learned_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute numeric diffs between an arm's audit dict and Learned's audit dict."""
    diff: dict[str, Any] = {}
    for key, arm_val in arm_audit.items():
        if key not in learned_audit:
            continue
        ref_val = learned_audit[key]
        if isinstance(arm_val, bool) or isinstance(ref_val, bool):
            continue
        if isinstance(arm_val, (int, float)) and isinstance(ref_val, (int, float)):
            diff[key] = float(arm_val) - float(ref_val)
        elif isinstance(arm_val, Mapping) and isinstance(ref_val, Mapping):
            sub = _compute_audit_diff(arm_val, ref_val)
            if sub:
                diff[key] = sub
        elif (
            isinstance(arm_val, list)
            and isinstance(ref_val, list)
            and all(isinstance(x, Mapping) and "name" in x for x in arm_val)
            and all(isinstance(x, Mapping) and "name" in x for x in ref_val)
        ):
            ref_by_name = {str(x["name"]): x for x in ref_val}
            layer_diffs: dict[str, Any] = {}
            for item in arm_val:
                lname = str(item["name"])
                if lname in ref_by_name:
                    sub = _compute_audit_diff(item, ref_by_name[lname])
                    if sub:
                        layer_diffs[lname] = sub
            if layer_diffs:
                diff[key] = layer_diffs
    return diff


def _evaluate_model_arm(
    arm_name: str,
    model: BayesianReturnModel,
    config: RunConfig,
    data: PreparedData,
    *,
    build_seconds: float,
    device: torch.device,
    weight_space_mod: Any | None = None,
    learned_wsp_audit: Mapping[str, Any] | None = None,
    learned_raw_audit: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    static_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one model arm across all benchmark metrics on validation & test."""
    model = model.to(device)
    model.eval()
    model.reset_clamp_stats()

    val_win, val_static, val_target = _split_tensors(data, "validation")
    test_win, test_static, test_target = _split_tensors(data, "test")
    _, _, train_target = _split_tensors(data, "train")

    baseline = fit_unconditional_gaussian(train_target.numpy())

    val_preds = predict_split(
        model, val_win, val_target, config.batch_size, device, static_inputs=val_static
    )
    test_preds = predict_split(
        model, test_win, test_target, config.batch_size, device, static_inputs=test_static
    )
    val_eval: EvaluationResult = evaluate_predictions(
        val_preds, data.normalizer, config, baseline=baseline
    )
    test_eval: EvaluationResult = evaluate_predictions(
        test_preds, data.normalizer, config, baseline=baseline
    )

    target_scale = float(data.normalizer.target_scale)
    test_loc_raw = np.asarray(
        data.normalizer.denormalize_targets(test_preds.location), dtype=np.float64
    )
    test_tgt_raw = np.asarray(
        data.normalizer.denormalize_targets(test_preds.target), dtype=np.float64
    )
    test_var_raw = np.asarray(test_preds.total_variance, dtype=np.float64) * (
        target_scale * target_scale
    )
    test_alea_raw = np.asarray(test_preds.aleatoric_variance, dtype=np.float64) * (
        target_scale * target_scale
    )
    test_epi_raw = np.asarray(np.maximum(test_preds.epistemic_variance, 0.0), dtype=np.float64) * (
        target_scale * target_scale
    )

    var_cal_raw = evaluate_variance_calibration(
        test_loc_raw,
        test_var_raw,
        test_tgt_raw,
        aleatoric_variance=test_alea_raw,
        epistemic_variance=test_epi_raw,
        bins=10,
    )
    var_cal_norm = evaluate_variance_calibration(
        test_preds.location,
        test_preds.total_variance,
        test_preds.target,
        aleatoric_variance=test_preds.aleatoric_variance,
        epistemic_variance=np.maximum(test_preds.epistemic_variance, 0.0),
        bins=10,
    )

    epi_share = float(
        np.mean(
            np.maximum(test_preds.epistemic_variance, 0.0)
            / np.maximum(test_preds.total_variance, 1e-24)
        )
    )
    alea_share = float(
        np.mean(test_preds.aleatoric_variance / np.maximum(test_preds.total_variance, 1e-24))
    )
    norm_rmse = float(np.sqrt(np.mean((test_preds.target - test_preds.location) ** 2)))
    r2_raw = _r2_score(test_tgt_raw, test_loc_raw)
    target_spearman = _safe_spearman(test_loc_raw, test_tgt_raw)

    ood_metrics = _compute_ood_epistemic_ratios(
        model,
        test_win,
        test_static,
        test_target,
        test_preds,
        config.batch_size,
        device,
    )

    snr_counts = _snr_param_counts(model)
    total_kl = float(model.kl_divergence().item())

    resolved_static_names = (
        list(static_names) if static_names is not None else static_feature_names_for_config(config)
    )
    wsp_audit_out: dict[str, Any] | None = None
    wsp_audit_diff: dict[str, Any] | None = None
    if weight_space_mod is not None and hasattr(weight_space_mod, "audit_model_weights"):
        audit_fn = weight_space_mod.audit_model_weights
        raw_res = _call_with_signature_adapter(
            audit_fn,
            {
                "model": model,
                "config": config,
                "data": data,
                "normalizer": data.normalizer,
                "feature_names": window_feature_names_for_config(config),
                "static_names": resolved_static_names,
            },
        )
        wsp_audit_out = _to_jsonable(raw_res)
        if learned_wsp_audit is not None and isinstance(wsp_audit_out, dict):
            wsp_audit_diff = _compute_audit_diff(wsp_audit_out, learned_wsp_audit)

    raw_audit = forensic_weight_audit(model, config, data=None, static_names=resolved_static_names)
    raw_audit_summary = {
        "total_kl_divergence": raw_audit["total_kl_divergence"],
        "counts": raw_audit["counts"],
        "skip_vs_mlp": raw_audit["skip_vs_mlp"],
    }
    raw_audit_diff = (
        _compute_audit_diff(raw_audit_summary, learned_raw_audit)
        if learned_raw_audit is not None
        else None
    )

    tm = test_eval.metrics
    vm = val_eval.metrics
    report: dict[str, Any] = {
        "arm": arm_name,
        "status": "ok",
        "wall_clock_seconds": float(build_seconds),
        "test_nll": float(tm["predictive_nll_normalized"]),
        "val_nll": float(vm["predictive_nll_normalized"]),
        "test_rmse": float(tm["rmse_raw_return"]),
        "test_rmse_normalized": norm_rmse,
        "pearson_r": float(tm["correlation"]),
        "spearman_rho": target_spearman,
        "uncertainty_error_spearman_rho": float(tm["total_uncertainty_error_spearman"]),
        "r2": r2_raw,
        "epistemic_share": epi_share,
        "aleatoric_share": alea_share,
        "mean_epistemic_std_raw": float(tm["mean_epistemic_std_raw"]),
        "mean_aleatoric_std_raw": float(tm["mean_aleatoric_std_raw"]),
        "mean_total_std_raw": float(tm["mean_total_std_raw"]),
        "mz_intercept_raw": var_cal_raw["mz_intercept"],
        "mz_intercept_normalized": var_cal_norm["mz_intercept"],
        "mz_slope": var_cal_raw["mz_slope"],
        "mz_r2": var_cal_raw["mz_r2"],
        "ence": var_cal_raw["ence"],
        "qlike_proxy": var_cal_raw["qlike_proxy"],
        "dispersion_ratio": var_cal_raw["dispersion_ratio"],
        "pit_ks": float(tm["pit_uniform_ks"]),
        "pit_mean": float(tm["pit_mean"]),
        "pit_variance": float(tm["pit_variance"]),
        "quantile_calibration_rmse": float(tm["quantile_calibration_rmse"]),
        "coverage_80": float(tm["coverage_80"]),
        "coverage_error_80": float(tm["coverage_error_80"]),
        "coverage_95": float(tm["coverage_95"]),
        "coverage_error_95": float(tm["coverage_error_95"]),
        "total_kl": total_kl,
        **ood_metrics,
        **snr_counts,
        "test_metrics_full": _to_jsonable(tm),
        "validation_metrics_full": _to_jsonable(vm),
        "variance_calibration_raw": _to_jsonable(var_cal_raw),
        "variance_calibration_normalized": _to_jsonable(var_cal_norm),
        "wsp_audit": wsp_audit_out,
        "wsp_audit_diff_vs_learned": wsp_audit_diff,
        "raw_audit_summary": raw_audit_summary,
        "raw_audit_diff_vs_learned": raw_audit_diff,
    }
    if extra:
        report["extra"] = _to_jsonable(extra)
    model.cpu()
    return report


def finetune_from_compiled(
    base_model: BayesianReturnModel,
    config: RunConfig,
    data: PreparedData,
    *,
    close: np.ndarray | None = None,
    epochs: int = _DEFAULT_FINETUNE_EPOCHS,
) -> TrainingResult:
    """Fine-tune a compiled model with Adam VI without resetting compiled weights."""
    ft_config = override_config(
        config,
        epochs=int(epochs),
        min_epochs=1,
        patience=int(epochs),
        kl_warmup_epochs=min(int(config.kl_warmup_epochs), int(epochs)),
    )
    device = resolve_device(ft_config.device)
    random.seed(ft_config.seed)
    np.random.seed(ft_config.seed)
    torch.manual_seed(ft_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(ft_config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True, warn_only=(device.type == "mps"))
    target_threads = (
        ft_config.num_threads if ft_config.num_threads > 0 else min(4, os.cpu_count() or 1)
    )
    if previous_threads != target_threads:
        torch.set_num_threads(target_threads)

    started = time.perf_counter()
    try:
        train_win, train_static, train_target = _split_tensors(data, "train")
        val_win, val_static, val_target = _split_tensors(data, "validation")
        test_win, test_static, test_target = _split_tensors(data, "test")

        tail_count = len(val_target)
        if ft_config.selection_val_tail_fraction < 1.0:
            tail_count = math.ceil(ft_config.selection_val_tail_fraction * tail_count)
        sel_offset = len(val_win) - tail_count
        sel_win = val_win[sel_offset:]
        sel_static = None if val_static is None else val_static[sel_offset:]
        sel_target = val_target[sel_offset:]

        model = copy.deepcopy(base_model).to(device)
        optimizer = _optimizer(model, ft_config)

        dev_train_win = train_win.to(device)
        dev_train_static = None if train_static is None else train_static.to(device)
        dev_train_target = train_target.to(device)
        dev_sel_win = sel_win.to(device)
        dev_sel_static = None if sel_static is None else sel_static.to(device)
        dev_sel_target = sel_target.to(device)
        precomputed_train = model.precompute_inputs(dev_train_win, dev_train_static)
        precomputed_sel = model.precompute_inputs(dev_sel_win, dev_sel_static)

        history: list[dict[str, float | str]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0

        for epoch in range(1, ft_config.epochs + 1):
            epoch_lr = lr_for_epoch(ft_config, epoch)
            for group in optimizer.param_groups:
                group["lr"] = epoch_lr * float(group.get("lr_scale", 1.0))

            train_nll, kl_value, objective = train_epoch(
                model,
                dev_train_win,
                dev_train_target,
                optimizer,
                ft_config,
                epoch,
                device,
                static_inputs=dev_train_static,
                shuffle=True,
                precomputed=precomputed_train,
            )
            beta = kl_weight_for_epoch(ft_config, epoch)
            if ft_config.eb_enabled and epoch >= _EB_BURNIN_EPOCHS:
                model.eb_update(max(beta, 0.05))

            model.reset_clamp_stats()
            selection_nll, selection_score = _score_selection_on_device(
                model,
                dev_sel_win,
                dev_sel_static,
                dev_sel_target,
                ft_config.batch_size,
                device,
                ft_config,
                precomputed=precomputed_sel,
            )
            history.append(
                {
                    "stage": "finetune",
                    "epoch": float(epoch),
                    "train_nll": train_nll,
                    "objective": objective,
                    "kl": kl_value,
                    "kl_weight": beta,
                    "validation_nll": selection_nll,
                    "selection_metric": selection_score,
                    "learning_rate": float(epoch_lr),
                }
            )
            if selection_score < best_metric:
                best_metric = selection_score
                best_epoch = epoch
                best_state = clone_state_dict(model.state_dict())

        assert best_state is not None
        model.load_state_dict(best_state, strict=True)

        baseline = fit_unconditional_gaussian(train_target.numpy())
        val_preds = predict_split(
            model,
            val_win,
            val_target,
            ft_config.batch_size,
            device,
            static_inputs=val_static,
            precomputed=(precomputed_sel if ft_config.selection_val_tail_fraction >= 1.0 else None),
        )
        test_preds = predict_split(
            model,
            test_win,
            test_target,
            ft_config.batch_size,
            device,
            static_inputs=test_static,
        )
        val_res = evaluate_predictions(val_preds, data.normalizer, ft_config, baseline=baseline)
        test_res = evaluate_predictions(test_preds, data.normalizer, ft_config, baseline=baseline)
        har_res: EvaluationResult | None = None
        if ft_config.target_mode == "log_realized_volatility" and close is not None:
            har_model = fit_har_rv(
                close,
                horizon=ft_config.horizon,
                anchors=data.train.end_bar,
                targets=train_target.numpy(),
            )
            count = len(data.test)
            har_preds = PredictionArrays(
                location=har_model.predict(close, data.test.end_bar),
                aleatoric_variance=np.full(count, har_model.residual_variance),
                epistemic_variance=np.zeros(count),
                total_variance=np.full(count, har_model.residual_variance),
                target=test_target.detach().cpu().numpy(),
            )
            har_res = evaluate_predictions(har_preds, data.normalizer, ft_config)

        model.cpu()
        model.eval()
        model.reset_clamp_stats()
        return TrainingResult(
            model=model,
            config=ft_config,
            data=data,
            baseline=baseline,
            validation=val_res,
            test=test_res,
            history=tuple(history),
            best_epoch=best_epoch,
            duration_seconds=max(0.0, time.perf_counter() - started),
            har_baseline=har_res,
        )
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn_only)


def _load_learned_from_checkpoint(
    checkpoint_path: Path,
    config: RunConfig,
    data: PreparedData,
) -> tuple[BayesianReturnModel, float, dict[str, Any]]:
    """Load a verified schema-8 Learned checkpoint matching ``config`` and ``data``."""
    payload = load_checkpoint_payload(checkpoint_path)
    ckpt_cfg = RunConfig.from_dict(payload["config"]).to_dict()
    cur_cfg = config.to_dict()
    mismatches = {
        k: (ckpt_cfg[k], cur_cfg[k])
        for k in cur_cfg
        if k != "device" and ckpt_cfg.get(k) != cur_cfg.get(k)
    }
    if mismatches:
        raise ValueError(
            f"Loaded checkpoint {checkpoint_path} config differs from target config: {mismatches}"
        )
    if payload["normalizer"] != data.normalizer.to_dict():
        raise ValueError(
            f"Loaded checkpoint {checkpoint_path} normalizer does not match prepared data"
        )
    predictor = BayesianPredictor.load(checkpoint_path, device="cpu")
    summary = payload["summary"]
    duration = float(summary.get("duration_seconds", 0.0))
    extra = {
        "best_epoch": summary.get("best_epoch"),
        "epochs_run": len(payload["history"]),
        "train_duration_seconds": duration,
        "har_baseline": summary.get("har_baseline"),
        "loaded_from_checkpoint": str(checkpoint_path),
    }
    return predictor.model.cpu(), duration, extra


def augment_prepared_data_with_harq_bv_j(
    market: MarketSeries,
    data: PreparedData,
    config: RunConfig,
) -> tuple[PreparedData, list[str], ModelConfig]:
    """Append causal HARQ-BV-J static features and refit the train normalizer."""
    horizons = config.rv_horizons or (config.horizon,)
    interval_ns = (
        int(config.expected_interval_ns)
        if config.expected_interval_ns > 0
        else infer_interval_ns(market.timestamp_ns)
    )

    def _augment_split(split: ExampleSplit) -> ExampleSplit:
        harq_cols = harq_bv_jump_features(
            market,
            horizons=horizons,
            anchors=split.end_bar,
            interval_ns=interval_ns,
        )
        assert split.static_inputs is not None
        combined = (
            np.hstack((split.static_inputs, harq_cols)).astype(np.float32)
            if split.static_inputs.shape[1] > 0
            else harq_cols.astype(np.float32)
        )
        return ExampleSplit(
            split.inputs,
            split.targets,
            split.start_bar,
            split.end_bar,
            split.target_end_bar,
            split.end_time_ns,
            static_inputs=combined,
        )

    tr_aug = _augment_split(data.train)
    va_aug = _augment_split(data.validation)
    te_aug = _augment_split(data.test)
    norm_aug = Normalizer.fit(
        tr_aug.inputs,
        tr_aug.targets,
        static_inputs=tr_aug.static_inputs,
        center_targets=(config.target_mode == "log_realized_volatility"),
    )
    aug_data = dataclasses.replace(
        data,
        train=tr_aug,
        validation=va_aug,
        test=te_aug,
        normalizer=norm_aug,
    )
    aug_names = static_feature_names_for_config(config) + list(harq_bv_jump_feature_names(horizons))
    assert tr_aug.static_inputs is not None
    aug_mcfg = dataclasses.replace(
        config.model_config, static_features=int(tr_aug.static_inputs.shape[1])
    )
    return aug_data, aug_names, aug_mcfg


def run_benchmark(
    config_path: Path,
    data_path: Path,
    out_path: Path,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
    device_override: str | None = None,
    finetune_epochs: int = _DEFAULT_FINETUNE_EPOCHS,
    learned_checkpoint_path: Path | None = None,
    load_learned_checkpoint_path: Path | None = None,
    audit_out_path: Path | None = None,
    include_harq_bv_j: bool = False,
) -> dict[str, Any]:
    """Execute the 5-way Weight-Space Compilation benchmark on one config + dataset."""
    raw_cfg = json.loads(config_path.read_text())
    if device_override is not None:
        raw_cfg["device"] = device_override
    config = RunConfig.from_dict(raw_cfg)
    device = resolve_device(config.device)

    market = load_market_series(data_path, exchange=exchange, symbol=symbol)
    data = prepare_data(market, config)
    train_win, train_static, train_target = _split_tensors(data, "train")
    val_win, val_static, val_target = _split_tensors(data, "validation")

    wsp_mod = _load_weight_space_module()
    arms: dict[str, Any] = {}

    # 1. Learned (Adam VI) — run or load first so other arms can diff against it.
    if load_learned_checkpoint_path is not None:
        learned_model, learned_elapsed, learned_extra = _load_learned_from_checkpoint(
            load_learned_checkpoint_path, config, data
        )
    else:
        t0 = time.perf_counter()
        learned_res = train_model(config, data, close=market.close)
        learned_elapsed = time.perf_counter() - t0
        learned_model = copy.deepcopy(learned_res.model).cpu()
        if learned_checkpoint_path is not None:
            save_checkpoint(learned_checkpoint_path, learned_res)
        learned_extra = {
            "best_epoch": learned_res.best_epoch,
            "epochs_run": len(learned_res.history),
            "train_duration_seconds": learned_res.duration_seconds,
            "har_baseline": (
                None if learned_res.har_baseline is None else learned_res.har_baseline.metrics
            ),
        }

    learned_raw_audit = forensic_weight_audit(learned_model, config, data=data)
    if audit_out_path is not None:
        audit_out_path.parent.mkdir(parents=True, exist_ok=True)
        audit_out_path.write_text(json.dumps(_to_jsonable(learned_raw_audit), indent=2))

    learned_raw_summary = {
        "total_kl_divergence": learned_raw_audit["total_kl_divergence"],
        "counts": learned_raw_audit["counts"],
        "skip_vs_mlp": {
            k: v for k, v in learned_raw_audit["skip_vs_mlp"].items() if k != "signal_contribution"
        },
    }

    feat_names = window_feature_names_for_config(config)
    stat_names = static_feature_names_for_config(config)

    learned_wsp_audit: dict[str, Any] | None = None
    if wsp_mod is not None and hasattr(wsp_mod, "audit_model_weights"):
        learned_wsp_audit = _to_jsonable(
            _call_with_signature_adapter(
                wsp_mod.audit_model_weights,
                {
                    "model": learned_model,
                    "config": config,
                    "data": data,
                    "normalizer": data.normalizer,
                    "feature_names": feat_names,
                    "static_names": stat_names,
                },
            )
        )

    arms["Learned"] = _evaluate_model_arm(
        "Learned",
        learned_model,
        config,
        data,
        build_seconds=learned_elapsed,
        device=device,
        weight_space_mod=wsp_mod,
        learned_wsp_audit=learned_wsp_audit,
        learned_raw_audit=learned_raw_summary,
        extra=learned_extra,
    )

    if wsp_mod is None:
        for missing_arm in (
            "WSP-0",
            "WSP-1",
            "WSP-2",
            f"WSP-1 + {finetune_epochs}-epoch Fine-Tune",
            "Learned + WSP-Patch",
        ):
            arms[missing_arm] = {
                "arm": missing_arm,
                "status": "skipped_missing_weight_space",
                "reason": "bayesian_neural.core.weight_space is not present in this checkout",
            }
    else:
        # 2. WSP-0 (compile_domain_prior_weights)
        base_wsp0 = copy.deepcopy(learned_model)
        t0 = time.perf_counter()
        wsp0_raw = _call_with_signature_adapter(
            wsp_mod.compile_domain_prior_weights,
            {
                "window_x": train_win,
                "static_x": train_static,
                "config": config,
                "feature_names": feat_names,
                "static_names": stat_names,
                "horizon_bars": config.horizon,
                "data": data,
                "normalizer": data.normalizer,
                "model": base_wsp0,
                "train_win": train_win,
                "train_static": train_static,
                "train_target": train_target,
                "train": data.train,
            },
        )
        wsp0_elapsed = time.perf_counter() - t0
        wsp0_model, wsp0_meta = _extract_model_from_wsp_result(wsp0_raw, base_wsp0)
        arms["WSP-0"] = _evaluate_model_arm(
            "WSP-0",
            wsp0_model,
            config,
            data,
            build_seconds=wsp0_elapsed,
            device=device,
            weight_space_mod=wsp_mod,
            learned_wsp_audit=learned_wsp_audit,
            learned_raw_audit=learned_raw_summary,
            extra=wsp0_meta,
        )

        # 3. WSP-1 (compile_analytical_weights)
        base_wsp1 = copy.deepcopy(learned_model)
        t0 = time.perf_counter()
        wsp1_raw = _call_with_signature_adapter(
            wsp_mod.compile_analytical_weights,
            {
                "window_x": train_win,
                "y": train_target,
                "static_x": train_static,
                "config": config,
                "feature_names": feat_names,
                "static_names": stat_names,
                "data": data,
                "normalizer": data.normalizer,
                "model": base_wsp1,
                "close": market.close,
                "train_win": train_win,
                "train_static": train_static,
                "train_target": train_target,
                "train": data.train,
                "train_split": data.train,
                "method": "wsp1",
            },
        )
        wsp1_elapsed = time.perf_counter() - t0
        wsp1_model, wsp1_meta = _extract_model_from_wsp_result(wsp1_raw, base_wsp1)
        arms["WSP-1"] = _evaluate_model_arm(
            "WSP-1",
            wsp1_model,
            config,
            data,
            build_seconds=wsp1_elapsed,
            device=device,
            weight_space_mod=wsp_mod,
            learned_wsp_audit=learned_wsp_audit,
            learned_raw_audit=learned_raw_summary,
            extra=wsp1_meta,
        )

        # 3b. WSP-2 (compile_analytical_weights, method="wsp2")
        base_wsp2 = copy.deepcopy(learned_model)
        t0 = time.perf_counter()
        wsp2_raw = _call_with_signature_adapter(
            wsp_mod.compile_analytical_weights,
            {
                "window_x": train_win,
                "y": train_target,
                "static_x": train_static,
                "config": config,
                "feature_names": feat_names,
                "static_names": stat_names,
                "data": data,
                "normalizer": data.normalizer,
                "model": base_wsp2,
                "close": market.close,
                "train_win": train_win,
                "train_static": train_static,
                "train_target": train_target,
                "train": data.train,
                "train_split": data.train,
                "method": "wsp2",
                "use_swim": True,
            },
        )
        wsp2_elapsed = time.perf_counter() - t0
        wsp2_model, wsp2_meta = _extract_model_from_wsp_result(wsp2_raw, base_wsp2)
        arms["WSP-2"] = _evaluate_model_arm(
            "WSP-2",
            wsp2_model,
            config,
            data,
            build_seconds=wsp2_elapsed,
            device=device,
            weight_space_mod=wsp_mod,
            learned_wsp_audit=learned_wsp_audit,
            learned_raw_audit=learned_raw_summary,
            extra=wsp2_meta,
        )

        if include_harq_bv_j:
            harq_data, harq_stat_names, harq_mcfg = augment_prepared_data_with_harq_bv_j(
                market, data, config
            )
            h_tr_w, h_tr_s, h_tr_y = _split_tensors(harq_data, "train")
            t0 = time.perf_counter()
            wsp2_harq_model = wsp_mod.compile_analytical_weights(
                h_tr_w,
                h_tr_y,
                h_tr_s,
                config=harq_mcfg,
                feature_names=feat_names,
                static_names=harq_stat_names,
                method="wsp2",
                use_swim=True,
            )
            wsp2_harq_elapsed = time.perf_counter() - t0
            arms["WSP-2 + HARQ-BV-J"] = _evaluate_model_arm(
                "WSP-2 + HARQ-BV-J",
                wsp2_harq_model,
                config,
                harq_data,
                build_seconds=wsp2_harq_elapsed,
                device=device,
                weight_space_mod=wsp_mod,
                static_names=harq_stat_names,
                extra={"static_feature_count": len(harq_stat_names)},
            )

        # 4. WSP-1 + 5-epoch Fine-Tune
        ft_name = f"WSP-1 + {finetune_epochs}-epoch Fine-Tune"
        t0 = time.perf_counter()
        ft_res = finetune_from_compiled(
            wsp1_model,
            config,
            data,
            close=market.close,
            epochs=finetune_epochs,
        )
        ft_elapsed = wsp1_elapsed + (time.perf_counter() - t0)
        arms[ft_name] = _evaluate_model_arm(
            ft_name,
            ft_res.model,
            config,
            data,
            build_seconds=ft_elapsed,
            device=device,
            weight_space_mod=wsp_mod,
            learned_wsp_audit=learned_wsp_audit,
            learned_raw_audit=learned_raw_summary,
            extra={
                "compile_seconds": wsp1_elapsed,
                "finetune_seconds": ft_res.duration_seconds,
                "best_epoch": ft_res.best_epoch,
                "epochs_run": len(ft_res.history),
            },
        )

        # 5. Learned + WSP-Patch (validation split only — never touch test!)
        val_only_data = copy.copy(data)
        base_patched = copy.deepcopy(learned_model)
        t0 = time.perf_counter()
        patch_raw = _call_with_signature_adapter(
            wsp_mod.patch_model_weights,
            {
                "model": base_patched,
                "val_window_x": val_win,
                "val_y": val_target,
                "val_static_x": val_static,
                "config": config,
                "data": val_only_data,
                "validation": data.validation,
                "val_split": data.validation,
                "split": data.validation,
                "normalizer": data.normalizer,
                "val_win": val_win,
                "val_static": val_static,
                "val_target": val_target,
                "window_inputs": val_win,
                "static_inputs": val_static,
                "targets": val_target,
            },
        )
        patch_elapsed = time.perf_counter() - t0
        patched_model, patch_meta = _extract_model_from_wsp_result(patch_raw, base_patched)
        arms["Learned + WSP-Patch"] = _evaluate_model_arm(
            "Learned + WSP-Patch",
            patched_model,
            config,
            data,
            build_seconds=patch_elapsed,
            device=device,
            weight_space_mod=wsp_mod,
            learned_wsp_audit=learned_wsp_audit,
            learned_raw_audit=learned_raw_summary,
            extra=patch_meta,
        )

    payload = {
        "benchmark": "weight_space_compilation",
        "config_path": str(config_path),
        "data_path": str(data_path),
        "weight_space_available": wsp_mod is not None,
        "device": str(device),
        "splits": {
            "train_examples": len(data.train),
            "validation_examples": len(data.validation),
            "test_examples": len(data.test),
            "target_scale": float(data.normalizer.target_scale),
            "target_center": float(data.normalizer.target_center),
        },
        "arms": arms,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_to_jsonable(payload), indent=2))
    return payload


def _format_summary_table(payload: Mapping[str, Any]) -> str:
    header = (
        f"{'Arm':<28} {'Time(s)':>8} {'TestNLL':>9} {'RMSE':>8} "
        f"{'Pearson':>8} {'R2':>8} {'OOD10x':>8} {'OOD20x':>8} "
        f"{'MZ_Slope':>9} {'ENCE':>8} {'PIT_KS':>8} {'Cov80/95':>11} {'KL':>9}"
    )
    lines = [header, "-" * len(header)]
    for arm_name, row in payload["arms"].items():
        if row.get("status") != "ok":
            lines.append(f"{arm_name:<28} SKIPPED ({row.get('status')})")
            continue
        mz_slope = row.get("mz_slope")
        mz_str = "None" if mz_slope is None else f"{mz_slope:9.4f}"
        cov = f"{row['coverage_80']:.3f}/{row['coverage_95']:.3f}"
        lines.append(
            f"{arm_name:<28} "
            f"{row['wall_clock_seconds']:8.2f} "
            f"{row['test_nll']:9.4f} "
            f"{row['test_rmse']:8.4f} "
            f"{row['pearson_r']:8.4f} "
            f"{row['r2']:8.4f} "
            f"{row['ood_epistemic_std_ratio_10x']:8.3f} "
            f"{row['ood_epistemic_std_ratio_20x']:8.3f} "
            f"{mz_str} "
            f"{row['ence']:8.4f} "
            f"{row['pit_ks']:8.4f} "
            f"{cov:>11} "
            f"{row['total_kl']:9.2f}"
        )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="5-way Weight-Space Compilation vs Adam VI BNN benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to canonical RunConfig JSON.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to OHLCV Parquet or CSV dataset.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to write JSON benchmark report.",
    )
    parser.add_argument(
        "--exchange",
        type=str,
        default=None,
        help="Optional Parquet exchange filter.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Optional Parquet symbol filter.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override (e.g. cpu, cuda, mps).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=_DEFAULT_FINETUNE_EPOCHS,
        help="Fine-tune epochs for WSP-1 + Fine-Tune arm (default: 5).",
    )
    parser.add_argument(
        "--learned-checkpoint",
        type=Path,
        default=None,
        help="Optional path to save the trained Learned schema-8 .pt checkpoint.",
    )
    parser.add_argument(
        "--load-learned-checkpoint",
        type=Path,
        default=None,
        help="Optional path to load a pre-trained Learned schema-8 .pt checkpoint.",
    )
    parser.add_argument(
        "--audit-out",
        type=Path,
        default=None,
        help="Optional path to save the Learned raw weight-space forensic audit JSON.",
    )
    parser.add_argument(
        "--include-harq-bv-j",
        action="store_true",
        help="Also benchmark WSP-2 with causal HARQ-BV-J static features.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    payload = run_benchmark(
        args.config,
        args.data,
        args.out,
        exchange=args.exchange,
        symbol=args.symbol,
        device_override=args.device,
        finetune_epochs=args.finetune_epochs,
        learned_checkpoint_path=args.learned_checkpoint,
        load_learned_checkpoint_path=args.load_learned_checkpoint,
        audit_out_path=args.audit_out,
        include_harq_bv_j=bool(args.include_harq_bv_j),
    )
    print(_format_summary_table(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
