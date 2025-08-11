#!/usr/bin/env python3
import torch
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
import json
import time
import logging

logger = logging.getLogger(__name__)

class BNNInference:
    def __init__(self, model, device='cpu', num_samples=20):
        self.model = model
        self.device = device
        self.num_samples = num_samples
        self.model.to(device)
        self.model.eval()
        
    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, device='cpu', num_samples=20):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = checkpoint['config']
        
        from .models import PytorchBNN
        model = PytorchBNN(
            window_size=config['window_size'],
            hidden_size=config['hidden_size']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return cls(model, device, num_samples)
    
    def validate_input(self, price_data: np.ndarray, volume_data: np.ndarray) -> bool:
        if len(price_data) != len(volume_data):
            raise ValueError("Price and volume data must have same length")
        if len(price_data) < self.model.window_size:
            raise ValueError(f"Need at least {self.model.window_size} data points, got {len(price_data)}")
        if np.isnan(price_data).any() or np.isnan(volume_data).any():
            raise ValueError("Input data contains NaN values")
        if np.isinf(price_data).any() or np.isinf(volume_data).any():
            raise ValueError("Input data contains infinite values")
        return True
    
    def preprocess(self, price_data: np.ndarray, volume_data: np.ndarray, 
                   price_stats: Tuple[float, float], volume_stats: Tuple[float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        from .preprocessing import BitcoinPreprocessor
        
        # Use centralized preprocessor to ensure identical preprocessing
        preprocessor = BitcoinPreprocessor()
        input_stats = (price_stats[0], price_stats[1], volume_stats[0], volume_stats[1])
        
        x_price, x_volume = preprocessor.preprocess_for_inference(
            price_data, volume_data, self.model.window_size, input_stats
        )
        
        return x_price.to(self.device), x_volume.to(self.device)
    
    def predict_single(self, x_price: torch.Tensor, x_volume: torch.Tensor) -> Dict[str, float]:
        start_time = time.time()
        
        with torch.no_grad():
            prediction, _ = self.model(x_price, x_volume)
        
        inference_time = time.time() - start_time
        
        return {
            'prediction': float(prediction.cpu().item()),
            'inference_time_ms': inference_time * 1000
        }
    
    def predict_with_uncertainty(self, x_price: torch.Tensor, x_volume: torch.Tensor) -> Dict[str, float]:
        import threading
        start_time = time.time()
        predictions = []
        
        # Thread-safe approach: use a lock to prevent concurrent model state changes
        if not hasattr(self, '_inference_lock'):
            self._inference_lock = threading.Lock()
            
        with self._inference_lock:
            # Store original mode
            was_training = self.model.training
            
            try:
                self.model.train()
                with torch.no_grad():
                    for _ in range(self.num_samples):
                        pred, _ = self.model(x_price, x_volume)
                        predictions.append(pred.cpu().item())
            finally:
                # Always restore original mode
                self.model.train(was_training)
        
        predictions = np.array(predictions)
        mean_pred = float(np.mean(predictions))
        std_pred = float(np.std(predictions))
        confidence_interval = (float(np.percentile(predictions, 2.5)), 
                              float(np.percentile(predictions, 97.5)))
        
        inference_time = time.time() - start_time
        
        return {
            'mean_prediction': mean_pred,
            'std_prediction': std_pred,
            'confidence_interval_95': confidence_interval,
            'num_samples': self.num_samples,
            'inference_time_ms': inference_time * 1000
        }
    
    def predict(self, price_data: np.ndarray, volume_data: np.ndarray,
                price_stats: Tuple[float, float], volume_stats: Tuple[float, float],
                with_uncertainty: bool = False) -> Dict[str, Any]:
        
        self.validate_input(price_data, volume_data)
        x_price, x_volume = self.preprocess(price_data, volume_data, price_stats, volume_stats)
        
        if with_uncertainty:
            result = self.predict_with_uncertainty(x_price, x_volume)
        else:
            result = self.predict_single(x_price, x_volume)
        
        result['model_info'] = {
            'window_size': self.model.window_size,
            'device': str(self.device),
            'parameters': sum(p.numel() for p in self.model.parameters())
        }
        
        return result
    
    def batch_predict(self, data_sequences: list, price_stats: Tuple[float, float], 
                     volume_stats: Tuple[float, float], with_uncertainty: bool = False) -> list:
        results = []
        
        for price_data, volume_data in data_sequences:
            try:
                result = self.predict(price_data, volume_data, price_stats, volume_stats, with_uncertainty)
                result['status'] = 'success'
            except Exception as e:
                result = {'status': 'error', 'error': str(e)}
            
            results.append(result)
        
        return results
    
    def to_torchscript(self, example_inputs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        if example_inputs is None:
            x_price = torch.randn(1, self.model.window_size, device=self.device)
            x_volume = torch.randn(1, self.model.window_size, device=self.device)
        else:
            x_price, x_volume = example_inputs
            
        self.model.eval()
        traced_model = torch.jit.trace(self.model, (x_price, x_volume))
        return traced_model