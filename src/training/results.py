import json
import time
import torch
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class TrainingMetrics:
    """Training metrics container"""
    train_loss: float
    val_loss: float
    train_vol_loss: float
    val_vol_loss: float
    main_correlation: float
    vol_correlation: float
    combined_fitness: float
    main_precision: float
    vol_precision: float
    
    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

class TrainingResult:
    """Complete training result container"""
    
    def __init__(self, model, multitask_wrapper, config: Dict[str, Any], 
                 history: Dict[str, list], final_metrics: TrainingMetrics,
                 asset_stats: Dict[str, Any], grokking_data: Optional[Dict] = None):
        self.model = model
        self.multitask_wrapper = multitask_wrapper
        self.config = config
        self.history = history
        self.final_metrics = final_metrics
        self.asset_stats = asset_stats
        self.grokking_data = grokking_data or {}
        self.timestamp = time.time()
        self.duration = 0  # Set by training function
        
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
            'model_state_dict': self.model.state_dict(),
            'multitask_wrapper_state_dict': self.multitask_wrapper.state_dict(),
            'config': self.config,
            'final_metrics': self.final_metrics.to_dict(),
            'asset_stats': self.asset_stats,
            'grokking_data': self.grokking_data,
            'timestamp': self.timestamp,
            'duration': self.duration,
            
            # Model architecture info
            'window_size': self.config['window_size'],
            'feature_sizes': [self.config['hidden_size'] * 2, self.config['hidden_size']],
            'bnn_sizes': [self.config['hidden_size'], 3],
            'use_student_t': True,
            'predict_volatility': True,
            'gamma': self.config['gamma'],
            'horizon': self.config['horizon'],
        }
        
        torch.save(checkpoint, path)
        
        # Save metrics and history as JSON
        json_path = path.replace('.pth', '_metrics.json')
        with open(json_path, 'w') as f:
            json.dump({
                'config': self.config,
                'final_metrics': self.final_metrics.to_dict(),
                'history': self.history,
                'grokking_data': self.grokking_data,
                'timestamp': self.timestamp,
                'duration': self.duration
            }, f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load training result from checkpoint"""
        checkpoint = torch.load(path, map_location='cpu')
        
        # Reconstruct model (would need actual model classes)
        # This is simplified - in real implementation would need proper model loading
        raise NotImplementedError("Model loading requires proper model reconstruction")
    
    def summary(self) -> Dict[str, Any]:
        """Get summary statistics"""
        return {
            'duration': self.duration,
            'epochs': len(self.history.get('train_loss', [])),
            'final_metrics': self.final_metrics.to_dict(),
            'best_correlation': max(self.history.get('main_correlation', [0])),
            'best_fitness': max(self.history.get('combined_fitness', [0])),
            'grokking_events': len(self.grokking_data.get('events', [])),
            'config_summary': {
                'preset': self.config.get('preset', 'custom'),
                'epochs': self.config['epochs'],
                'hidden_size': self.config['hidden_size'],
                'grokking': self.config.get('grokking', False)
            }
        }