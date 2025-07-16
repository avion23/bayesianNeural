#!/usr/bin/env python3
"""Simple reward prediction with confidence from BNN"""
import torch
import numpy as np
from typing import Tuple, List
import logging
from dataclasses import dataclass

@dataclass
class RewardPrediction:
    """Simple reward prediction with confidence"""
    predicted_reward: float
    confidence: float  # 0-1 scale
    uncertainty: float  # standard deviation

class RewardPredictor:
    """Converts BNN output to reward prediction with confidence"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def predict_reward(self, predicted_mean: float, predicted_std: float) -> RewardPrediction:
        """
        Convert BNN prediction to reward prediction with confidence
        
        Args:
            predicted_mean: Mean of predicted reward
            predicted_std: Standard deviation of predicted reward
            
        Returns:
            RewardPrediction with reward value and confidence
        """
        # Confidence inversely related to uncertainty
        # Higher std = lower confidence
        max_std = 0.1  # Assume max reasonable std
        confidence = max(0.0, min(1.0, 1.0 - (predicted_std / max_std)))
        
        return RewardPrediction(
            predicted_reward=predicted_mean,
            confidence=confidence,
            uncertainty=predicted_std
        )
    
    def batch_predict_rewards(self, predictions: List[Tuple[float, float]]) -> List[RewardPrediction]:
        """Generate reward predictions for batch"""
        return [self.predict_reward(mean, std) for mean, std in predictions]

def run_example():
    """Example of how to use the reward predictor"""
    
    predictor = RewardPredictor()
    
    # Example BNN predictions
    predictions = [
        (0.05, 0.02),   # High reward, low uncertainty
        (-0.02, 0.01),  # Negative reward, low uncertainty  
        (0.01, 0.08),   # Small reward, high uncertainty
        (0.03, 0.03),   # Medium reward, medium uncertainty
    ]
    
    print("=== Reward Predictions ===")
    print(f"{'Reward':<10} {'Confidence':<12} {'Uncertainty':<12}")
    print("-" * 35)
    
    for mean, std in predictions:
        result = predictor.predict_reward(mean, std)
        print(f"{result.predicted_reward:<10.4f} {result.confidence:<12.3f} {result.uncertainty:<12.4f}")

if __name__ == "__main__":
    run_example()