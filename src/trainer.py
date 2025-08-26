import torch
import torch.nn.functional as F
import numpy as np
import logging
from .models import BNN
from .utils import compute_loss, beta_schedule, sample_predictions, compute_metrics
logger = logging.getLogger(__name__)

def batch_train_step(model, optimizer, x_price, x_volume, target, vol_target=None, dataset_size=1, beta=1.0, scaler=None, vol_weight=0.2, multitask_wrapper=None):
    model.train()
    device = next(model.parameters()).device
    
    
    optimizer.zero_grad()
    
    outputs = model(x_price, x_volume)
    
    main_loss, vol_loss_component = compute_loss(outputs, target, vol_target, model.likelihood, dataset_size, beta, 0.0)
    
    if vol_target is not None and "volatility" in outputs:
        vol_loss = torch.nn.functional.mse_loss(outputs["volatility"], vol_target)
    else:
        vol_loss = torch.tensor(0.0, device=target.device)
    
    main_precision, vol_precision = 1.0, vol_weight
    if multitask_wrapper is not None:
        total_loss, main_precision, vol_precision = multitask_wrapper(main_loss, vol_loss)
    else:
        total_loss = main_loss + vol_weight * vol_loss
    
    if scaler is not None:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.4)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.4)
        optimizer.step()
    
    return total_loss, vol_loss, main_precision, vol_precision

class BNNTrainer:
    def __init__(self, model, optimizer, scheduler=None, patience=25, 
                 warmup_epochs=10, max_beta=None, schedule_type='linear',
                 validation_samples=1, correlation_trend_window=5, use_amp=True, 
                 per_batch_beta=True, use_smooth_schedule=False, loss_variance_window=10):
        self.model = model
        self.optimizer = optimizer  
        self.scheduler = scheduler
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.max_beta = max_beta
        self.schedule_type = schedule_type
        self.validation_samples = validation_samples
        self.correlation_trend_window = correlation_trend_window
        self.use_amp = use_amp and torch.backends.mps.is_available()
        self.per_batch_beta = per_batch_beta
        self.use_smooth_schedule = use_smooth_schedule
        self.loss_variance_window = loss_variance_window
        
        self.scaler = None
        if self.use_amp:
            logger.info("AMP disabled on MPS due to float64 compatibility - using standard precision")
        
        self.best_correlation = -1
        self.patience_counter = 0
        self.correlation_history = []
        self.beta_history = []
        self.loss_history = []
        self.current_step = 0
        
    def train_epoch(self, train_loader, epoch, total_epochs):
        dataset_size = len(train_loader.dataset)
        total_steps = total_epochs * len(train_loader)
        losses = []
        
        for x_price, x_volume, target in train_loader:
            if self.per_batch_beta:
                beta = beta_schedule(self.current_step, total_steps, dataset_size, "step", 
                                   self.schedule_type, 0.5, max_beta=self.max_beta, smooth=self.use_smooth_schedule)
            else:
                beta = beta_schedule(epoch, total_epochs, dataset_size, "epoch", 
                                   self.schedule_type, max_beta=self.max_beta)
            
            loss_tuple = batch_train_step(self.model, self.optimizer, x_price, x_volume, target, 
                                        dataset_size=dataset_size, beta=beta, scaler=self.scaler)
            losses.append(loss_tuple[0])
            self.current_step += 1
        
        avg_loss = sum(losses) / len(losses)
        self.loss_history.append(avg_loss)
        return avg_loss, beta
    
    def validate(self, val_loader, target_stats=None):
        self.model.eval()
        all_predictions, all_targets = [], []
        device = next(self.model.parameters()).device
        
        with torch.no_grad():
            for x_price, x_volume, target in val_loader:
                x_price, x_volume, target = x_price.to(device), x_volume.to(device), target.to(device)
                
                predictions = sample_predictions(self.model, x_price, x_volume, self.validation_samples)
                all_predictions.append(predictions['mean'])
                all_targets.append(target)
        
        predictions_tensor = torch.cat(all_predictions)
        targets_tensor = torch.cat(all_targets)
        
        return compute_metrics(predictions_tensor, targets_tensor, target_stats)
    
    def _check_loss_stability(self):
        if len(self.loss_history) < self.loss_variance_window:
            return True
        
        recent_losses = self.loss_history[-self.loss_variance_window:]
        loss_variance = np.var(recent_losses)
        loss_mean = np.mean(recent_losses)
        
        cv = np.sqrt(loss_variance) / (loss_mean + 1e-8)
        return cv < 1.0
    
    
    def _check_correlation_trend(self):
        if len(self.correlation_history) < self.correlation_trend_window:
            return False
        
        recent = self.correlation_history[-self.correlation_trend_window:]
        trend_slope = (recent[-1] - recent[0]) / len(recent)
        return trend_slope < -0.001
    
    def train(self, train_loader, val_loader, num_epochs, progress_logger=None, target_stats=None):
        dataset_size = len(train_loader.dataset)
        best_model_state = None
        
        features = []
        if self.use_amp: features.append("AMP")
        if self.per_batch_beta: features.append("per-batch-β")
        features.append(f"{self.model.likelihood}")
        if self.use_smooth_schedule: features.append("smooth-KL")
        feature_str = "+".join(features) if features else "standard"
        
        logger.info(f"Enhanced BNN training [{feature_str}]: {num_epochs} epochs, warmup={self.warmup_epochs}, "f"beta_schedule={self.schedule_type}, patience={self.patience}")
        
        for epoch in range(num_epochs):
            train_loss, current_beta = self.train_epoch(train_loader, epoch, num_epochs)
            val_metrics = self.validate(val_loader, target_stats)
            correlation = val_metrics['correlation']
            
            self.correlation_history.append(correlation)
            self.beta_history.append(current_beta)
            
            is_stable = self._check_loss_stability()
            if not is_stable:
                logger.warning(f"Training instability detected at epoch {epoch+1} (high loss variance)")
            
            if self.scheduler:
                self.scheduler.step()
            
            if correlation > self.best_correlation:
                self.best_correlation = correlation
                self.patience_counter = 0
                import copy
                best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                self.patience_counter += 1
            
            trend_info = ""
            if len(self.correlation_history) >= 5:
                recent_trend = np.mean(self.correlation_history[-5:]) - np.mean(self.correlation_history[-10:-5]) if len(self.correlation_history) >= 10 else 0
                trend_info = f", trend={recent_trend:+.4f}"
            
            stability_marker = "" if not is_stable else ""
            logger.info(f"Epoch {epoch+1:3d}: loss={train_loss:.4e}, val_corr={correlation:.4f}, "f"beta={current_beta:.3f}, patience={self.patience_counter}/{self.patience}{trend_info} {stability_marker}")
            
            if self.patience_counter >= self.patience:
                if epoch >= self.warmup_epochs * 2:
                    logger.info(f"Early stopping at epoch {epoch+1} (best_corr={self.best_correlation:.4f})")
                    break
                else:
                    logger.info(f"Patience exceeded but continuing due to warmup (epoch {epoch+1})")
                    self.patience_counter = max(0, self.patience_counter - 5)
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        final_features = []
        if self.use_amp and self.scaler: final_features.append(f"AMP ({self.scaler.get_scale():.0f}x scale)")
        elif self.use_amp: final_features.append("AMP (disabled on MPS)")
        if self.per_batch_beta: final_features.append("smooth β-annealing")
        final_features.append(f"{self.model.likelihood} likelihood")
        if self.use_smooth_schedule: final_features.append("smooth KL schedule")
        
        logger.info(f"Enhanced training completed [{', '.join(final_features)}]. Best correlation: {self.best_correlation:.4f}")
        return self.model