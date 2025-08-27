import torch
import torch.nn as nn
class MultiTaskLossWrapper(nn.Module):
    """Learned uncertainty weighting for multi-task loss balancing"""
    def __init__(self):
        super().__init__()
        
        self.log_sigma_main = nn.Parameter(torch.zeros(1))
        self.log_sigma_vol = nn.Parameter(torch.zeros(1))
        
        # Register hooks to clamp multitask parameters
        self.log_sigma_main.register_hook(lambda grad: self._clamp_param(self.log_sigma_main, -5, 5))
        self.log_sigma_vol.register_hook(lambda grad: self._clamp_param(self.log_sigma_vol, -5, 5))
    
    def _clamp_param(self, param, min_val, max_val):
        with torch.no_grad():
            param.clamp_(min_val, max_val)
        return None
    
    def forward(self, main_loss, vol_loss):
        """
        Uncertainty-based multi-task loss weighting
        Based on: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
        """
        
        log_sigma_main_clamped = self.log_sigma_main.clamp(-5, 5)
        log_sigma_vol_clamped = self.log_sigma_vol.clamp(-5, 5)
        
        precision_main = torch.exp(-log_sigma_main_clamped)
        precision_vol = torch.exp(-log_sigma_vol_clamped)
        
        weighted_main = precision_main * main_loss + log_sigma_main_clamped
        weighted_vol = precision_vol * vol_loss + log_sigma_vol_clamped
        
        total_loss = weighted_main + weighted_vol
        return total_loss, precision_main.item(), precision_vol.item()
    
    def scale(self, main_loss, vol_loss):
        return self.forward(main_loss, vol_loss)