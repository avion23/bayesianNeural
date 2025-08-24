import torch
import torch.nn as nn
class MultiTaskLossWrapper(nn.Module):
    """Learned uncertainty weighting for multi-task loss balancing"""
    def __init__(self):
        super().__init__()
        
        self.log_sigma_main = nn.Parameter(torch.zeros(1))
        self.log_sigma_vol = nn.Parameter(torch.zeros(1))
    
    def forward(self, main_loss, vol_loss):
        """
        Uncertainty-based multi-task loss weighting
        Based on: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
        """
        
        precision_main = torch.exp(-self.log_sigma_main)
        precision_vol = torch.exp(-self.log_sigma_vol)
        
        weighted_main = precision_main * main_loss + self.log_sigma_main
        weighted_vol = precision_vol * vol_loss + self.log_sigma_vol
        
        total_loss = weighted_main + weighted_vol
        return total_loss, precision_main.item(), precision_vol.item()
    
    def scale(self, main_loss, vol_loss):
        return self.forward(main_loss, vol_loss)