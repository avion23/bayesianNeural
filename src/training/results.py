import json
import time
import torch
from typing import Dict, Any
from dataclasses import dataclass, asdict


@dataclass
class TrainingMetrics:
    """Training metrics container"""

    train_loss: float
    val_loss: float
    main_correlation: float
    combined_fitness: float
    kl_divergence: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class TrainingResult:
    """Complete training result container"""

    def __init__(
        self,
        model,
        multitask_wrapper,
        config: Dict[str, Any],
        history: Dict[str, list],
        final_metrics: TrainingMetrics,
        asset_stats: Dict[str, Any],
        duration: float = 0.0,
    ):
        self.model = model
        self.multitask_wrapper = multitask_wrapper
        self.config = config
        self.history = history
        self.final_metrics = final_metrics
        self.asset_stats = asset_stats
        self.timestamp = time.time()
        self.duration = duration

    @property
    def fitness(self) -> float:
        """Primary fitness metric for optimization"""
        return self.final_metrics.combined_fitness

    @property
    def correlation(self) -> float:
        """Primary correlation metric"""
        return self.final_metrics.main_correlation

    def save(self, path: str):
        """Save complete training result"""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "multitask_wrapper_state_dict": None,
            "config": self.config,
            "final_metrics": self.final_metrics.to_dict(),
            "asset_stats": self.asset_stats,
            "timestamp": self.timestamp,
            "duration": self.duration,
            # Model architecture info (updated for new BNN init)
            "window_size": self.config["window_size"],
            "bnn_sizes": [
                self.config["hidden_size"],
                self.config["hidden_size"] // 2,
                (2 if self.config["likelihood"] == "gaussian" else 1),
            ],
            "likelihood": self.config["likelihood"],
            "prior_std": self.config["prior_std"],
            "gamma": self.config["gamma"],
            "horizon": self.config["horizon"],
            "volatility_window": self.config.get("volatility_window", 60),
        }

        torch.save(checkpoint, path)

        # Save metrics and history as JSON
        json_path = path.replace(".pth", "_metrics.json")
        with open(json_path, "w") as f:
            json.dump(
                {
                    "config": self.config,
                    "final_metrics": self.final_metrics.to_dict(),
                    "history": self.history,
                    "timestamp": self.timestamp,
                    "duration": self.duration,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str):
        """Load training result from checkpoint"""
        checkpoint = torch.load(path, map_location="cpu")

        # Reconstruct model (would need actual model classes)
        # This is simplified - in real implementation would need proper model loading
        raise NotImplementedError("Model loading requires proper model reconstruction")

    def summary(self) -> Dict[str, Any]:
        """Get summary statistics"""
        return {
            "duration": self.duration,
            "epochs": len(self.history.get("train_loss", [])),
            "final_metrics": self.final_metrics.to_dict(),
            "best_correlation": max(self.history.get("main_correlation", [0])),
            "best_fitness": max(self.history.get("main_correlation", [0])),
            "config_summary": {
                "preset": self.config.get("preset", "custom"),
                "epochs": self.config["epochs"],
                "hidden_size": self.config["hidden_size"],
                "likelihood": self.config["likelihood"],
                "volatility_window": self.config.get("volatility_window", 60),
            },
        }
