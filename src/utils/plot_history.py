"""Plot training history: loss curves, metrics, and diagnostic panels."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    show: bool = False,
    title: str = "Training History",
) -> str:
    """Plot training and validation loss/metrics from history dict.

    Args:
        history: Dict with keys like 'train_loss', 'val_loss', 'main_correlation', etc.
        save_path: Path to save the figure. If None, auto-generates.
        show: Whether to call plt.show().
        title: Plot title.

    Returns:
        Path to saved figure.
    """
    has_val = len(history.get("val_loss", [])) > 0
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # Determine layout
    n_plots = 2  # loss + correlation at minimum
    if has_val:
        n_plots = 3

    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    idx = 0

    # Plot 1: Loss
    ax = axes[idx]
    ax.plot(epochs, history["train_loss"], "b-", label="train", alpha=0.8)
    if has_val:
        ax.plot(epochs, history["val_loss"], "r-", label="val", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    idx += 1

    # Plot 2: Correlation
    ax = axes[idx]
    ax.plot(epochs, history["main_correlation"], "g-", label="correlation", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Correlation")
    ax.set_title("Correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    idx += 1

    # Plot 3: Beta values (if available)
    if "beta_values" in history and idx < n_plots:
        ax = axes[idx]
        ax.plot(epochs, history["beta_values"], "m-", label="beta", alpha=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Beta")
        ax.set_title("KL Weight (Beta)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        idx += 1

    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()

    if save_path is None:
        save_path = str(Path.cwd() / "training_history.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)

    return save_path
