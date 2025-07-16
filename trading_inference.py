#!/usr/bin/env python3
"""Inference script for generating trading signals from trained BNN"""
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import pyro
import argparse
import logging
import sys
from datetime import datetime
from typing import List, Tuple

from train_single_pass import SinglePassBNN, SinglePassDataset
from simple_checkpoint import load_simple_checkpoint
from trading_signals import RewardPredictor, RewardPrediction

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
logger = logging.getLogger(__name__)

class RewardInference:
    """Generate reward predictions from trained BNN model"""
    
    def __init__(self, model_path: str):
        """
        Args:
            model_path: Path to saved model checkpoint
        """
        self.model_path = model_path
        self.reward_predictor = RewardPredictor()
        
        # Load model
        self.model, self.guide = self._load_model()
        self.model.eval()
        
        logger.info(f"Loaded model from {model_path}")
    
    def _load_model(self) -> Tuple[SinglePassBNN, object]:
        """Load trained model from checkpoint"""
        try:
            model, guide, metadata = load_simple_checkpoint(self.model_path)
            return model, guide
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict_batch(self, price_sequences: torch.Tensor, 
                     volume_sequences: torch.Tensor,
                     num_samples: int = 50) -> List[Tuple[float, float]]:
        """
        Generate predictions for batch of sequences
        
        Args:
            price_sequences: Tensor of price sequences (batch_size, window_size)
            volume_sequences: Tensor of volume sequences (batch_size, window_size)
            num_samples: Number of samples for uncertainty estimation
            
        Returns:
            List of (mean, std) predictions
        """
        predictions = []
        
        with torch.no_grad():
            for i in range(price_sequences.shape[0]):
                price_seq = price_sequences[i:i+1]
                volume_seq = volume_sequences[i:i+1]
                
                # Sample from posterior
                samples = []
                for _ in range(num_samples):
                    # Sample from guide (approximate posterior)
                    pyro.sample_fn = self.guide
                    dist = self.model(price_seq, volume_seq)
                    samples.append(dist.mean.item())
                
                # Calculate statistics
                mean_pred = np.mean(samples)
                std_pred = np.std(samples)
                
                predictions.append((mean_pred, std_pred))
        
        return predictions
    
    def predict_single(self, price_sequence: torch.Tensor, 
                      volume_sequence: torch.Tensor,
                      num_samples: int = 50) -> Tuple[float, float]:
        """Generate prediction for single sequence"""
        predictions = self.predict_batch(
            price_sequence.unsqueeze(0), 
            volume_sequence.unsqueeze(0),
            num_samples
        )
        return predictions[0]
    
    def generate_reward_predictions(self, price_sequences: torch.Tensor,
                                  volume_sequences: torch.Tensor,
                                  num_samples: int = 50) -> List[RewardPrediction]:
        """Generate reward predictions for batch of sequences"""
        predictions = self.predict_batch(price_sequences, volume_sequences, num_samples)
        return self.reward_predictor.batch_predict_rewards(predictions)
    
    def process_live_data(self, data: pd.DataFrame, 
                         window_size: int = 512) -> List[RewardPrediction]:
        """
        Process live market data to generate reward predictions
        
        Args:
            data: DataFrame with 'midprice' and 'volume' columns
            window_size: Sequence length for model input
            
        Returns:
            List of reward predictions
        """
        if len(data) < window_size:
            logger.warning(f"Not enough data: {len(data)} < {window_size}")
            return []
        
        # Prepare sequences using same normalization as training
        dataset = SinglePassDataset(data, window_size, stride=1)
        
        # Get the most recent sequence
        price_seq, volume_seq, _ = dataset[-1]
        
        # Generate prediction
        mean_pred, std_pred = self.predict_single(price_seq, volume_seq)
        
        # Generate reward prediction
        reward_pred = self.reward_predictor.predict_reward(mean_pred, std_pred)
        
        logger.info(f"Prediction: reward={mean_pred:.4f}, uncertainty={std_pred:.4f}")
        logger.info(f"Confidence: {reward_pred.confidence:.3f}")
        
        return [reward_pred]

def run_inference_example():
    """Example of how to use reward inference"""
    
    # Load some test data
    try:
        data = pd.read_csv('btc_training_fixed.csv')
        logger.info(f"Loaded {len(data)} data points")
    except FileNotFoundError:
        logger.error("No test data found. Please ensure btc_training_fixed.csv exists.")
        return
    
    # Create inference engine
    try:
        inference = RewardInference('single_pass_simple_checkpoint.pkl')
    except Exception as e:
        logger.error(f"Failed to create inference engine: {e}")
        return
    
    # Generate predictions for last 10 sequences
    window_size = 512
    n_sequences = 10
    
    if len(data) < window_size + n_sequences:
        logger.error(f"Not enough data for {n_sequences} sequences")
        return
    
    # Process recent data
    recent_data = data.iloc[-(window_size + n_sequences):].reset_index(drop=True)
    
    predictions = []
    for i in range(n_sequences):
        # Get data window
        end_idx = window_size + i
        window_data = recent_data.iloc[:end_idx]
        
        # Generate prediction
        pred_list = inference.process_live_data(window_data, window_size)
        if pred_list:
            predictions.append(pred_list[0])
    
    # Display results
    print(f"\n=== Reward Predictions for Last {n_sequences} Periods ===")
    print(f"{'#':<3} {'Reward':<10} {'Confidence':<10} {'Uncertainty':<10}")
    print("-" * 35)
    
    for i, pred in enumerate(predictions):
        print(f"{i+1:<3} {pred.predicted_reward:<10.4f} "
              f"{pred.confidence:<10.3f} {pred.uncertainty:<10.4f}")
    
    # Summary statistics
    avg_reward = np.mean([p.predicted_reward for p in predictions])
    avg_confidence = np.mean([p.confidence for p in predictions])
    avg_uncertainty = np.mean([p.uncertainty for p in predictions])
    
    print(f"\n=== Summary ===")
    print(f"Average reward: {avg_reward:.4f}")
    print(f"Average confidence: {avg_confidence:.3f}")
    print(f"Average uncertainty: {avg_uncertainty:.4f}")

def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='Reward Prediction Inference')
    parser.add_argument('--model', default='single_pass_simple_checkpoint.pkl', 
                       help='Path to model checkpoint')
    parser.add_argument('--csv', default='btc_training_fixed.csv', 
                       help='CSV data file')
    parser.add_argument('--window', type=int, default=512, 
                       help='Window size')
    parser.add_argument('--sequences', type=int, default=10, 
                       help='Number of recent sequences to analyze')
    parser.add_argument('--samples', type=int, default=50, 
                       help='Number of samples for uncertainty estimation')
    
    args = parser.parse_args()
    
    # Load data
    try:
        data = pd.read_csv(args.csv)
        logger.info(f"Loaded {len(data)} data points from {args.csv}")
    except FileNotFoundError:
        logger.error(f"Data file not found: {args.csv}")
        return
    
    # Create inference engine
    try:
        inference = RewardInference(args.model)
    except Exception as e:
        logger.error(f"Failed to create inference engine: {e}")
        return
    
    # Analyze recent sequences
    if len(data) < args.window + args.sequences:
        logger.error(f"Not enough data for {args.sequences} sequences")
        return
    
    recent_data = data.iloc[-(args.window + args.sequences):].reset_index(drop=True)
    
    print(f"Analyzing {args.sequences} recent sequences...")
    
    predictions = []
    for i in range(args.sequences):
        end_idx = args.window + i
        window_data = recent_data.iloc[:end_idx]
        
        pred_list = inference.process_live_data(window_data, args.window)
        if pred_list:
            predictions.append(pred_list[0])
    
    # Display results
    print(f"\n=== Reward Predictions ===")
    print(f"{'#':<3} {'Reward':<10} {'Confidence':<10} {'Uncertainty':<10}")
    print("-" * 35)
    
    for i, pred in enumerate(predictions):
        print(f"{i+1:<3} {pred.predicted_reward:<10.4f} "
              f"{pred.confidence:<10.3f} {pred.uncertainty:<10.4f}")
    
    # Summary
    if predictions:
        avg_reward = np.mean([p.predicted_reward for p in predictions])
        avg_confidence = np.mean([p.confidence for p in predictions])
        avg_uncertainty = np.mean([p.uncertainty for p in predictions])
        
        print(f"\n=== Summary ===")
        print(f"Average reward: {avg_reward:.4f}")
        print(f"Average confidence: {avg_confidence:.3f}")
        print(f"Average uncertainty: {avg_uncertainty:.4f}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_inference_example()
    else:
        main()