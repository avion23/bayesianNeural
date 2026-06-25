#!/usr/bin/env python3
"""CMA-ES convergence visualization dashboard.

Usage:
    python scripts/viz_cma_convergence.py <results_dir> [--compare <dir>...] [--out <png>] [--no-show]
"""

import argparse
import json
import os
import sys
import pickle
from pathlib import Path

import numpy as np


CMA_FAILURE_PENALTY = 1e20

PARAM_NAMES = ["lr", "gamma", "horizon", "hidden_size", "prior_std", "rho_init", "window_size"]
PARAM_LABELS = {
    "lr": "Learning Rate",
    "gamma": "Gamma",
    "horizon": "Horizon",
    "hidden_size": "Hidden Size",
    "prior_std": "Prior Std",
    "rho_init": "Rho Init",
    "window_size": "Window Size",
}


def load_results(results_dir):
    """Load optimization_results.json and optionally cma_state.pkl from a directory."""
    results_path = os.path.join(results_dir, "optimization_results.json")
    if not os.path.isfile(results_path):
        return None, None

    with open(results_path) as f:
        data = json.load(f)

    state = None
    state_path = os.path.join(results_dir, "cma_state.pkl")
    if os.path.isfile(state_path):
        try:
            with open(state_path, "rb") as f:
                state = pickle.load(f)
        except Exception:
            pass

    return data, state


def extract_arrays(data):
    """Extract per-evaluation arrays from all_results."""
    all_results = data.get("all_results", [])
    if not all_results:
        return None

    evaluations = np.array([r["evaluation"] for r in all_results])
    fitnesses = np.array([r["fitness"] for r in all_results])

    # Clip CMA_FAILURE values for display
    fitness_display = np.clip(fitnesses, -1e10, CMA_FAILURE_PENALTY)

    # Running best-so-far (max)
    running_max = np.maximum.accumulate(fitnesses)

    # Parameter traces
    params = {}
    for name in PARAM_NAMES:
        key = name
        if key not in all_results[0]:
            # try common aliases
            aliases = {"lr": "learning_rate"}
            key = aliases.get(name, name)
        if key in all_results[0]:
            params[name] = np.array([r[key] for r in all_results])

    # Fold robustness
    mean_fold = np.array([r.get("mean_fold_fitness", np.nan) for r in all_results])
    fold_std = np.array([r.get("fold_std", np.nan) for r in all_results])

    return {
        "evaluations": evaluations,
        "fitnesses": fitnesses,
        "fitness_display": fitness_display,
        "running_max": running_max,
        "params": params,
        "mean_fold": mean_fold,
        "fold_std": fold_std,
    }


def plot_dashboard(datasets, out_path=None, no_show=False):
    """Create the multi-panel convergence dashboard."""
    import matplotlib
    if no_show or out_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    n_datasets = len(datasets)
    # Determine subplot layout
    # Panel 1: fitness, Panel 2: params (7 subplots), Panel 3: fold robustness, Panel 4: title
    # We use GridSpec: 1 row for title, then panels stacked
    n_param_panels = len(PARAM_NAMES)

    fig = plt.figure(figsize=(16, 18))
    gs = fig.add_gridspec(
        3 + n_param_panels, n_datasets,
        hspace=0.4, wspace=0.35,
        height_ratios=[1.2] + [1.0] * n_param_panels + [1.2, 1.0],
    )

    colors = plt.cm.tab10(np.linspace(0, 1, max(n_datasets, 1)))

    # ---- Panel 4 (title) ----
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    title_lines = ["CMA-ES Convergence Dashboard"]
    for i, (label, data, state) in enumerate(datasets):
        meta = data
        best_f = meta.get("best_fitness", "N/A")
        total_evals = meta.get("total_evaluations", "N/A")
        total_time = meta.get("total_time", "N/A")
        target_mode = meta.get("target_mode", "N/A")
        activation = meta.get("activation", "N/A")
        n_results = len(meta.get("all_results", []))
        line = (
            f"[{label}]  best_fitness={best_f}  evals={total_evals}  "
            f"entries={n_results}  time={total_time}  "
            f"target_mode={target_mode}  activation={activation}"
        )
        title_lines.append(line)
    ax_title.text(
        0.5, 0.95, "\n".join(title_lines),
        transform=ax_title.transAxes, fontsize=11,
        verticalalignment="top", horizontalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8),
    )

    # ---- Panel 1: Fitness over evaluations ----
    for col_idx, (label, data, state) in enumerate(datasets):
        arrs = extract_arrays(data)
        if arrs is None:
            continue
        ax = fig.add_subplot(gs[1, col_idx])
        # scatter: clip failures for display
        mask_ok = arrs["fitnesses"] < CMA_FAILURE_PENALTY
        mask_fail = ~mask_ok

        if np.any(mask_ok):
            ax.scatter(
                arrs["evaluations"][mask_ok], arrs["fitness_display"][mask_ok],
                s=12, alpha=0.5, c=[colors[col_idx]], label="fitness",
            )
        if np.any(mask_fail):
            ax.scatter(
                arrs["evaluations"][mask_fail], np.full(np.sum(mask_fail), 1e10),
                s=12, alpha=0.3, c="red", marker="x", label="CMA failure",
            )
        ax.plot(
            arrs["evaluations"], arrs["running_max"],
            color="black", linewidth=1.5, label="best-so-far",
        )
        ax.set_xlabel("Evaluation")
        ax.set_ylabel("Fitness")
        ax.set_title(f"Fitness ({label})", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        ax.tick_params(labelsize=7)

    # ---- Panel 2: Parameter traces ----
    for pi, pname in enumerate(PARAM_NAMES):
        for col_idx, (label, data, state) in enumerate(datasets):
            arrs = extract_arrays(data)
            if arrs is None or pname not in arrs["params"]:
                continue
            ax = fig.add_subplot(gs[2 + pi, col_idx])
            vals = arrs["params"][pname]
            evals = arrs["evaluations"]
            fitnesses = arrs["fitnesses"]

            # Color by fitness using viridis
            norm = Normalize(vmin=np.nanmin(fitnesses), vmax=np.nanmax(fitnesses))
            cmap = plt.cm.viridis
            for j in range(len(evals) - 1):
                c = cmap(norm(fitnesses[j]))
                ax.plot(evals[j:j+2], vals[j:j+2], color=c, linewidth=0.8, alpha=0.7)
            # Add colorbar on rightmost column
            if col_idx == n_datasets - 1 and pi == 0:
                sm = ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
                cbar.set_label("Fitness", fontsize=7)
                cbar.ax.tick_params(labelsize=6)

            ax.set_ylabel(PARAM_LABELS.get(pname, pname), fontsize=7)
            if pi == 0:
                ax.set_title(f"Param Traces ({label})", fontsize=9)
            if pi == n_param_panels - 1:
                ax.set_xlabel("Evaluation")
            ax.tick_params(labelsize=6)

    # ---- Panel 3: Fold robustness ----
    for col_idx, (label, data, state) in enumerate(datasets):
        arrs = extract_arrays(data)
        if arrs is None:
            continue
        ax = fig.add_subplot(gs[2 + n_param_panels, col_idx])
        valid = ~(np.isnan(arrs["mean_fold"]) | np.isnan(arrs["fold_std"]))
        if np.any(valid):
            sc = ax.scatter(
                arrs["mean_fold"][valid], arrs["fold_std"][valid],
                c=arrs["fitnesses"][valid], cmap="viridis", s=12, alpha=0.6,
            )
            fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
        ax.set_xlabel("Mean Fold Fitness")
        ax.set_ylabel("Fold Std")
        ax.set_title(f"Fold Robustness ({label})", fontsize=9)
        ax.tick_params(labelsize=7)

    fig.suptitle("", fontsize=1)  # spacer
    try:
        plt.tight_layout(rect=[0, 0, 1, 0.98])
    except ValueError:
        pass  # some axes combos don't support tight_layout

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")

    if not no_show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="CMA-ES convergence dashboard")
    parser.add_argument("results_dir", help="Path to CMA results directory")
    parser.add_argument("--compare", nargs="*", default=[], help="Additional results dirs to compare")
    parser.add_argument("--out", default=None, help="Output PNG path")
    parser.add_argument("--no-show", action="store_true", help="Don't display the plot")
    args = parser.parse_args()

    datasets = []

    # Load primary
    data, state = load_results(args.results_dir)
    if data is None:
        print(f"ERROR: No optimization_results.json found in {args.results_dir}", file=sys.stderr)
        sys.exit(2)
    label = os.path.basename(args.results_dir.rstrip("/"))
    datasets.append((label, data, state))

    # Load comparison dirs
    for comp_dir in args.compare:
        data_c, state_c = load_results(comp_dir)
        if data_c is None:
            print(f"WARNING: No optimization_results.json in {comp_dir}, skipping", file=sys.stderr)
            continue
        label_c = os.path.basename(comp_dir.rstrip("/"))
        datasets.append((label_c, data_c, state_c))

    if not datasets:
        print("ERROR: No valid results directories found", file=sys.stderr)
        sys.exit(2)

    # Check we have data
    total_entries = sum(len(d.get("all_results", [])) for _, d, _ in datasets)
    if total_entries == 0:
        print("ERROR: All results directories have empty all_results", file=sys.stderr)
        sys.exit(2)

    out_path = args.out
    if out_path is None:
        out_path = os.path.join(args.results_dir, "convergence_dashboard.png")

    plot_dashboard(datasets, out_path=out_path, no_show=args.no_show)


if __name__ == "__main__":
    main()
