import torch
import torch.nn.functional as F
import numpy as np
import logging
from .models import BNN
from .utils import elbo_loss, gaussian_nll_loss, student_t_nll_loss, smooth_kl_annealing
logger = logging.getLogger(__name__)
def batch_train_step(model, optimizer, x_price, x_volume, target, vol_target, dataset_size, beta, scaler=None, use_aleatoric=True, use_student_t=False, vol_weight=0.2, multitask_wrapper=None):
    model.train()
    device = next(model.parameters()).device
    # Transfer to device - pin_memory doesn't auto-transfer to MPS
    x_price, x_volume, target = x_price.to(device), x_volume.to(device), target.to(device)
    vol_target = vol_target.to(device) if vol_target is not None else None
    
    optimizer.zero_grad()
    
    
    outputs = model(x_price, x_volume)
    
    
    if hasattr(model, 'predict_volatility') and model.predict_volatility:
        if use_student_t and hasattr(model, 'use_student_t') and model.use_student_t:
            pred_mean, pred_log_scale, pred_log_df, vol_pred, kl_div = outputs
            
            pred_log_df = torch.clamp(pred_log_df, min=-2, max=5)  
            main_loss = student_t_nll_loss(pred_mean, pred_log_scale, pred_log_df, target, kl_div, dataset_size, beta)
        elif use_aleatoric and hasattr(model, 'predict_variance') and model.predict_variance:
            pred_mean, pred_log_var, vol_pred, kl_div = outputs
            main_loss = gaussian_nll_loss(pred_mean, pred_log_var, target, kl_div, dataset_size, beta)
        else:
            prediction, vol_pred, kl_div = outputs
            main_loss = elbo_loss(prediction, target, kl_div, dataset_size, beta)
        
        
        vol_loss = F.mse_loss(vol_pred, vol_target) if vol_target is not None else 0.0
        
        
        if multitask_wrapper is not None:
            total_loss, main_precision, vol_precision = multitask_wrapper(main_loss, vol_loss)
        else:
            total_loss = main_loss + vol_weight * vol_loss
            main_precision, vol_precision = 1.0, vol_weight
    else:
        
        if use_student_t and hasattr(model, 'use_student_t') and model.use_student_t:
            pred_mean, pred_log_scale, pred_log_df, kl_div = outputs
            pred_log_df = torch.clamp(pred_log_df, min=-2, max=5)  
            total_loss = student_t_nll_loss(pred_mean, pred_log_scale, pred_log_df, target, kl_div, dataset_size, beta)
        elif use_aleatoric and hasattr(model, 'predict_variance') and model.predict_variance:
            pred_mean, pred_log_var, kl_div = outputs
            total_loss = gaussian_nll_loss(pred_mean, pred_log_var, target, kl_div, dataset_size, beta)
        else:
            prediction, kl_div = outputs
            total_loss = elbo_loss(prediction, target, kl_div, dataset_size, beta)
        vol_loss = 0.0
        main_precision, vol_precision = 1.0, 1.0
    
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
    
    return total_loss.item(), vol_loss if isinstance(vol_loss, (int, float)) else vol_loss.item(), main_precision, vol_precision
def compute_metrics(predictions, targets, target_stats=None):
    if isinstance(predictions, np.ndarray):
        predictions = torch.from_numpy(predictions)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)
    
    device = predictions.device if hasattr(predictions, 'device') else torch.device('cpu')
    predictions = predictions.to(device)
    targets = targets.to(device)
    
    if target_stats:
        target_mean, target_std = target_stats
        if hasattr(target_mean, 'item'):
            target_mean, target_std = target_mean.item(), target_std.item()
        predictions = predictions * target_std + target_mean
        targets = targets * target_std + target_mean
    
    # Fast correlation for MPS - use NumPy on CPU
    if torch.std(targets) > 1e-8 and torch.std(predictions) > 1e-8:
        p_np, t_np = predictions.cpu().numpy(), targets.cpu().numpy()
        try:
            correlation = np.corrcoef(p_np, t_np)[0,1]
            correlation = 0.0 if np.isnan(correlation) else correlation
        except:
            correlation = 0.0
        correlation_p = 0.0
    else:
        correlation, correlation_p = 0.0, 1.0
        
    mae = torch.mean(torch.abs(targets - predictions)).item()
    mse = torch.mean((targets - predictions) ** 2).item()
    
    return {
        'loss': mse,
        'correlation': correlation,
        'correlation_p': correlation_p,
        'mae': mae
    }
def get_beta_schedule(step, total_steps, dataset_size, warmup_steps=None, max_beta=None, schedule_type='linear', use_smooth_schedule=False):
    if use_smooth_schedule:
        if max_beta is None:
            max_beta = min(0.01, 20000.0 / dataset_size)
        return smooth_kl_annealing(step, total_steps, min_beta=1e-6, max_beta=max_beta, schedule_type='sigmoid')
    
    if warmup_steps is None:
        warmup_steps = max(1, int(total_steps * 0.5))
    
    if max_beta is None:
        max_beta = min(0.1, 50000.0 / dataset_size)
    
    if step < warmup_steps:
        return 0.001
    
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    
    if schedule_type == 'cosine':
        beta_factor = 0.5 * (1 - np.cos(np.pi * progress * 0.8))
    elif schedule_type == 'exponential':
        beta_factor = progress ** 3
    else:
        beta_factor = progress
    
    return min(max_beta, 0.001 + (max_beta - 0.001) * beta_factor)
def get_beta_schedule_epoch(epoch, total_epochs, dataset_size, warmup_epochs=10, max_beta=None, schedule_type='linear'):
    if max_beta is None:
        max_beta = min(1.0, 100000.0 / dataset_size)
    
    if epoch < warmup_epochs:
        return 0.01
    
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    progress = min(1.0, progress)
    
    if schedule_type == 'cosine':
        beta_factor = 0.5 * (1 - np.cos(np.pi * progress))
    elif schedule_type == 'exponential':
        beta_factor = progress ** 2
    else:
        beta_factor = progress
    
    return min(max_beta, 0.01 + (max_beta - 0.01) * beta_factor)
class BNNTrainer:
    def __init__(self, model, optimizer, scheduler=None, patience=25, 
                 warmup_epochs=10, max_beta=None, beta_schedule='linear',
                 validation_samples=1, correlation_trend_window=5, use_amp=True, 
                 per_batch_beta=True, use_aleatoric=True, use_student_t=False, 
                 use_smooth_schedule=False, loss_variance_window=10):
        self.model = model
        self.optimizer = optimizer  
        self.scheduler = scheduler
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.max_beta = max_beta
        self.beta_schedule = beta_schedule
        self.validation_samples = validation_samples
        self.correlation_trend_window = correlation_trend_window
        self.use_amp = use_amp and torch.backends.mps.is_available()
        self.per_batch_beta = per_batch_beta
        self.use_aleatoric = use_aleatoric
        self.use_student_t = use_student_t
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
                warmup_steps = self.warmup_epochs * len(train_loader)
                beta = get_beta_schedule(self.current_step, total_steps, dataset_size, 
                                       warmup_steps, self.max_beta, self.beta_schedule, 
                                       self.use_smooth_schedule)
            else:
                beta = get_beta_schedule_epoch(epoch, total_epochs, dataset_size, 
                                             self.warmup_epochs, self.max_beta, self.beta_schedule)
            
            loss = batch_train_step(self.model, self.optimizer, x_price, x_volume, target, 
                                  dataset_size, beta, self.scaler, self.use_aleatoric, self.use_student_t)
            losses.append(loss)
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
                # Transfer to device - pin_memory doesn't auto-transfer to MPS
                x_price, x_volume, target = x_price.to(device), x_volume.to(device), target.to(device)
                
                batch_predictions = []
                for _ in range(self.validation_samples):
                    if self.use_student_t and hasattr(self.model, 'use_student_t') and self.model.use_student_t:
                        pred_mean, pred_log_scale, pred_log_df, _ = self.model(x_price, x_volume)
                        batch_predictions.append(pred_mean)
                    elif self.use_aleatoric and hasattr(self.model, 'predict_variance') and self.model.predict_variance:
                        pred_mean, pred_log_var, _ = self.model(x_price, x_volume)
                        batch_predictions.append(pred_mean)
                    else:
                        prediction, _ = self.model(x_price, x_volume)
                        batch_predictions.append(prediction)
                
                avg_prediction = torch.stack(batch_predictions).mean(dim=0)
                all_predictions.append(avg_prediction)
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
        if self.use_student_t: features.append("Student-t")
        elif self.use_aleatoric: features.append("aleatoric")
        if self.use_smooth_schedule: features.append("smooth-KL")
        feature_str = "+".join(features) if features else "standard"
        
        logger.info(f"Enhanced BNN training [{feature_str}]: {num_epochs} epochs, warmup={self.warmup_epochs}, "f"beta_schedule={self.beta_schedule}, patience={self.patience}")
        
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
            
            stability_marker = "⚠️" if not is_stable else ""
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
        if self.use_student_t: final_features.append("Student-t likelihood")
        elif self.use_aleatoric: final_features.append("aleatoric uncertainty")
        if self.use_smooth_schedule: final_features.append("smooth KL schedule")
        
        logger.info(f"Enhanced training completed [{', '.join(final_features)}]. Best correlation: {self.best_correlation:.4f}")
        return self.model