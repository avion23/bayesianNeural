#!/usr/bin/env python3
"""Ablation study: Bayesian machinery vs pure ML on BTC data.

Compares three configurations:
  A) Current (EB + small beta) — effectively no Bayesian regularization
  B) Real Bayesian (no EB, big beta) — KL actually regularizes
  C) Pure ML (no EB, no KL) — deterministic net equivalent
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import time
import torch
import copy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.training.core import run_training
from src.data_preparation import prepare_tensors
from torch.utils.data import TensorDataset

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------
BASE_COMMON = {
    "activation": "npn",
    "likelihood": "gaussian",
    "prior_std": 0.05,
    "epochs": 30,
    "hidden_size": 128,
    "window_size": 30,
    "batch_size": 256,
    "learning_rate": 0.001,
    "target_mode": "forward_return",
    "horizon": 5,
    "gamma": 1.0,
    "num_features": 6,
    "grad_clip": 1.0,
    "beta_schedule": "cosine",
    "beta_warmup_epochs": 5,
    "rho_init": -3.0,
}

CONFIGS = {
    "A_current_eb_small_beta": {
        **BASE_COMMON,
        "max_beta": 0.01,
        "eb_enabled": True,
        "eb_burnin_epochs": 3,
    },
    "B_real_bayesian": {
        **BASE_COMMON,
        "max_beta": 1.0,
        "eb_enabled": False,
    },
    "C_pure_ml_no_kl": {
        **BASE_COMMON,
        "max_beta": 0.0,
        "eb_enabled": False,
    },
}

DATA_FILE = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "btc_training.parquet"
)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "ablation_study.json")


def main():
    # ── 1. Load data once ───────────────────────────────────────────────
    print("=" * 72)
    print("ABLATION STUDY: Bayesian vs Deterministic BNN")
    print("=" * 72)

    data_path = os.path.abspath(DATA_FILE)
    if not os.path.exists(data_path):
        print(f"ERROR: Data file not found: {data_path}")
        sys.exit(1)

    # Use the first config to prepare tensors (they share data params)
    ref_config = copy.deepcopy(CONFIGS["A_current_eb_small_beta"])
    print(f"\nLoading data from {data_path} ...")
    train_tensors, val_tensors, asset_stats = prepare_tensors(
        [data_path], ref_config
    )

    # Wrap in TensorDataset for DataLoader compatibility
    train_dataset = TensorDataset(train_tensors[0], train_tensors[1])
    val_dataset = TensorDataset(val_tensors[0], val_tensors[1])
    preloaded = (train_dataset, val_dataset, asset_stats)

    n_train = len(train_dataset)
    n_val = len(val_dataset)
    n_features = train_tensors[0].shape[-1]
    print(f"  Train samples: {n_train:,}")
    print(f"  Val samples:   {n_val:,}")
    print(f"  Features:      {n_features}")
    print(f"  Window size:   {ref_config['window_size']}")

    # Update num_features to match actual data
    for name in CONFIGS:
        CONFIGS[name]["num_features"] = n_features

    # ── 2. Train all three configs ──────────────────────────────────────
    results = {}
    for cfg_name, cfg in CONFIGS.items():
        print(f"\n{'─' * 72}")
        print(f"Training: {cfg_name}")
        print(f"  max_beta={cfg['max_beta']}, eb_enabled={cfg.get('eb_enabled', False)}")
        print(f"{'─' * 72}")

        # Deep copy config so validate_config mutations don't bleed across runs
        run_cfg = copy.deepcopy(cfg)
        t0 = time.time()
        result = run_training(
            run_cfg,
            preloaded_data=preloaded,
        )
        wall_time = time.time() - t0

        fm = result["final_metrics"]
        kl_val = fm.get("kl_divergence", 0.0)
        post_std = result["model"].posterior_width_diagnostics()

        # Prior variance (same for all layers unless EB changed it)
        prior_var = result["model"].bnn_layers[0].prior_var.item()

        entry = {
            "correlation": fm.get("main_correlation", 0.0),
            "directional_accuracy": fm.get("directional_accuracy", 0.0),
            "long_short_edge": fm.get("long_short_edge", 0.0),
            "strategy_gross_return": fm.get("strategy_gross_return", 0.0),
            "strategy_fee_return": fm.get("strategy_fee_return", 0.0),
            "strategy_net_return": fm.get("strategy_net_return", 0.0),
            "strategy_turnover": fm.get("strategy_turnover", 0.0),
            "trade_coverage": fm.get("trade_coverage", 0.0),
            "active_directional_accuracy": fm.get("active_directional_accuracy", 0.0),
            "active_trade_count": fm.get("active_trade_count", 0),
            "kl_divergence": kl_val,
            "posterior_std": post_std,
            "prior_variance": prior_var,
            "train_loss": fm.get("train_loss", 0.0),
            "val_loss": fm.get("val_loss", 0.0),
            "wall_time_s": wall_time,
            "training_duration_s": result.get("duration", wall_time),
            "epochs_run": len(result["history"]["train_loss"]),
        }
        results[cfg_name] = entry

        print(f"  Correlation:      {entry['correlation']:+.4f}")
        print(f"  Directional Acc:  {entry['directional_accuracy']:.4f}")
        print(f"  Net Return:       {entry['strategy_net_return']:+.6f}")
        print(f"  KL Divergence:    {entry['kl_divergence']:.4f}")
        print(f"  Posterior std:    {entry['posterior_std']:.6f}")
        print(f"  Prior variance:   {entry['prior_variance']:.6f}")
        print(f"  Wall time:        {entry['wall_time_s']:.1f}s")

        # Free GPU/MPS memory between runs
        del result
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── 3. Print comparison table ───────────────────────────────────────
    print("\n" + "=" * 72)
    print("COMPARISON TABLE")
    print("=" * 72)

    header = f"{'Metric':<32} {'A: EB+smallβ':>16} {'B: Real Bayes':>16} {'C: Pure ML':>16}"
    print(header)
    print("─" * len(header))

    rows = [
        ("Correlation", "correlation", "+.4f"),
        ("Directional Accuracy", "directional_accuracy", ".4f"),
        ("Long-Short Edge", "long_short_edge", "+.4f"),
        ("Strategy Gross Return", "strategy_gross_return", "+.6f"),
        ("Strategy Fee Return", "strategy_fee_return", "+.6f"),
        ("Strategy Net Return", "strategy_net_return", "+.6f"),
        ("Trade Coverage", "trade_coverage", ".4f"),
        ("Active Dir. Accuracy", "active_directional_accuracy", ".4f"),
        ("Active Trade Count", "active_trade_count", "d"),
        ("KL Divergence", "kl_divergence", ".4f"),
        ("Posterior Std", "posterior_std", ".6f"),
        ("Prior Variance", "prior_variance", ".6f"),
        ("Train Loss", "train_loss", ".6f"),
        ("Val Loss", "val_loss", ".6f"),
        ("Wall Time (s)", "wall_time_s", ".1f"),
        ("Epochs Run", "epochs_run", "d"),
    ]

    cfg_names = list(CONFIGS.keys())
    for label, key, fmt in rows:
        vals = [results[c][key] for c in cfg_names]
        cells = [format(v, fmt) for v in vals]
        print(f"{label:<32} {cells[0]:>16} {cells[1]:>16} {cells[2]:>16}")

    # ── 4. Determine winner ─────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("ANALYSIS")
    print("=" * 72)

    net_returns = {c: results[c]["strategy_net_return"] for c in cfg_names}
    best_return_cfg = max(net_returns, key=net_returns.get)

    correlations = {c: results[c]["correlation"] for c in cfg_names}
    best_corr_cfg = max(correlations, key=correlations.get)

    dir_accs = {c: results[c]["directional_accuracy"] for c in cfg_names}
    best_dir_cfg = max(dir_accs, key=dir_accs.get)

    kls = {c: results[c]["kl_divergence"] for c in cfg_names}

    print(f"\nBest net return:  {best_return_cfg} ({net_returns[best_return_cfg]:+.6f})")
    print(f"Best correlation: {best_corr_cfg} ({correlations[best_corr_cfg]:+.4f})")
    print(f"Best dir. acc.:   {best_dir_cfg} ({dir_accs[best_dir_cfg]:.4f})")

    print("\nKL divergence by config:")
    for c in cfg_names:
        print(f"  {c}: {kls[c]:.4f}")

    # Does BNN provide value over pure ML?
    ml_return = results["C_pure_ml_no_kl"]["strategy_net_return"]
    bayes_return = results["B_real_bayesian"]["strategy_net_return"]
    current_return = results["A_current_eb_small_beta"]["strategy_net_return"]

    print("\n--- Does the Bayesian machinery help? ---")
    if bayes_return > ml_return:
        delta = bayes_return - ml_return
        print(f"  Real Bayesian BEATS pure ML by {delta:+.6f} net return.")
        print("  -> KL regularization provides value.")
    elif bayes_return < ml_return:
        delta = ml_return - bayes_return
        print(f"  Pure ML BEATS real Bayesian by {delta:+.6f} net return.")
        print("  -> KL regularization hurts; the net is better without it.")
    else:
        print("  Real Bayesian and pure ML have identical net return.")

    if current_return > bayes_return:
        print(f"\n  Current config (EB + small beta) beats real Bayesian.")
        print("  -> EB effectively nullifies KL; the config acts like a warm restart.")
    elif current_return < bayes_return:
        print(f"\n  Real Bayesian beats current config.")
        print("  -> Current config's tiny beta leaves Bayesian value on the table.")

    if current_return > ml_return:
        print(f"\n  Current config beats pure ML — EB provides indirect benefit.")
    else:
        print(f"\n  Current config does NOT beat pure ML — EB may be adding noise.")

    # ── 5. Save results ─────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_payload = {
        "configs": {k: {kk: vv for kk, vv in v.items() if kk != "threshold_sweep"}
                    for k, v in results.items()},
        "config_definitions": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("threshold_sweep",)}
            for k, v in CONFIGS.items()
        },
    }
    # Remove threshold_sweep from results if present
    for k in save_payload["configs"]:
        save_payload["configs"][k].pop("threshold_sweep", None)

    with open(RESULTS_FILE, "w") as f:
        json.dump(save_payload, f, indent=2, default=str)
    print(f"\nResults saved to {RESULTS_FILE}")
    print("=" * 72)


if __name__ == "__main__":
    main()
