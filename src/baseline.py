"""Baseline models for comparison with BNN predictions."""

import numpy as np
import torch


class LinearBaseline:
    """Ridge regression baseline on flattened feature windows."""
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.model = None
        
    def fit(self, train_loader, device="cpu"):
        """Train ridge regression on flattened windows."""
        from sklearn.linear_model import Ridge
        
        all_x, all_y = [], []
        for x_price, target in train_loader:
            if isinstance(x_price, torch.Tensor):
                x_np = x_price.cpu().numpy()
            else:
                x_np = x_price
            if isinstance(target, torch.Tensor):
                y_np = target.cpu().numpy()
            else:
                y_np = target
            # Flatten (batch, window, features) -> (batch, window*features)
            if x_np.ndim == 3:
                x_np = x_np.reshape(x_np.shape[0], -1)
            all_x.append(x_np)
            all_y.append(y_np)
        
        X = np.concatenate(all_x, axis=0)
        y = np.concatenate(all_y, axis=0)
        
        # Remove non-finite and clip extreme values
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[valid], y[valid]
        X = np.clip(X, -10.0, 10.0)  # Clip extreme values for numerical stability
        
        if len(X) < 10:
            self.model = None
            return
        
        self.model = Ridge(alpha=max(self.alpha, 10.0))  # High alpha for noisy financial data
        self.model.fit(X, y)
    
    def predict(self, x):
        """Predict on (batch, window, features) or (batch, window*features)."""
        if self.model is None:
            return np.zeros(len(x))
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if x.ndim == 3:
            x = x.reshape(x.shape[0], -1)
        valid = np.isfinite(x).all(axis=1)
        preds = np.zeros(len(x))
        preds[valid] = self.model.predict(x[valid])
        return preds
    
    @torch.no_grad()
    def evaluate(self, val_loader, device="cpu"):
        """Evaluate and return metrics dict matching BNN format."""
        from src.utils import compute_metrics, compute_threshold_sweep
        
        all_preds, all_targets = [], []
        for x_price, target in val_loader:
            preds = self.predict(x_price)
            if isinstance(target, torch.Tensor):
                t_np = target.cpu().numpy()
            else:
                t_np = target
            all_preds.append(preds)
            all_targets.append(t_np)
        
        preds_t = torch.from_numpy(np.concatenate(all_preds)).float()
        targets_t = torch.from_numpy(np.concatenate(all_targets)).float()
        
        metrics = compute_metrics(preds_t, targets_t, fee_bps=0.0, trade_threshold=0.0)
        
        return {
            "val_loss": float(((preds_t - targets_t) ** 2).mean()),
            "main_correlation": float(np.nan_to_num(metrics["correlation"])),
            "directional_accuracy": float(metrics["directional_accuracy"]),
            "long_short_edge": float(metrics["long_short_edge"]),
            "strategy_gross_return": 0.0,
            "strategy_fee_return": 0.0,
            "strategy_net_return": 0.0,
            "strategy_turnover": 0.0,
            "trade_coverage": 0.0,
            "strategy_threshold": 0.0,
            "active_directional_accuracy": 0.0,
            "active_trade_count": 0,
        }


class PersistenceBaseline:
    """Always predicts 0 (mean of normalized targets)."""
    
    @torch.no_grad()
    def evaluate(self, val_loader, device="cpu"):
        """Evaluate and return metrics dict matching BNN format."""
        from src.utils import compute_metrics
        
        all_targets = []
        for x_price, target in val_loader:
            if isinstance(target, torch.Tensor):
                t_np = target.cpu().numpy()
            else:
                t_np = target
            all_targets.append(t_np)
        
        targets_np = np.concatenate(all_targets)
        preds_t = torch.zeros(len(targets_np))
        targets_t = torch.from_numpy(targets_np).float()
        
        metrics = compute_metrics(preds_t, targets_t, fee_bps=0.0, trade_threshold=0.0)
        
        return {
            "val_loss": float(((preds_t - targets_t) ** 2).mean()),
            "main_correlation": float(np.nan_to_num(metrics["correlation"])),
            "directional_accuracy": float(metrics["directional_accuracy"]),
            "long_short_edge": float(metrics["long_short_edge"]),
            "strategy_gross_return": 0.0,
            "strategy_fee_return": 0.0,
            "strategy_net_return": 0.0,
            "strategy_turnover": 0.0,
            "trade_coverage": 0.0,
            "strategy_threshold": 0.0,
            "active_directional_accuracy": 0.0,
            "active_trade_count": 0,
        }
