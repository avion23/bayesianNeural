# BTC Delayed Rewards BNN

A Bayesian Neural Network system for Bitcoin price prediction using delayed reward learning. Trained on 6.6M minute-level records spanning 2015-2025.

## Features

- **Bayesian Neural Networks**: Uncertainty quantification for financial predictions
- **Delayed Reward Learning**: 60-minute prediction horizon with amplified signals
- **Multi-scale Architecture**: Temporal convolutions (3, 7, 15 minute kernels)
- **Massive Dataset**: 6.6M minute-level BTC records from 4 exchanges
- **Extreme Events**: Preserves major market moves (38% COVID crash, etc.)
- **Scalable Training**: Handles large datasets with efficient batching

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Download Data

```bash
./run_overnight_download.sh
```

### Train Model

```bash
python train_scalable.py --csv btc_training_fixed.csv --window 32 --stride 1 --batch_size 2048 --hidden 256
```

### Run Inference

```bash
python inference.py --checkpoint checkpoints/latest.pt --csv btc_training_fixed.csv
```

## Architecture

### BNN Model
- **Multi-scale temporal convolutions** for pattern recognition
- **Hierarchical Student-t priors** for robust uncertainty
- **Adaptive pooling** for window-size independence
- **PyroModule layers** with variational inference

### Data Pipeline
- **Multi-exchange aggregation** (Binance, Coinbase, Kraken, OKX)
- **Resumable downloads** with progress tracking
- **Quality filtering** (removes zero volume, preserves extreme moves)
- **Delayed rewards** with 60-minute prediction horizon

## Dataset

- **Size**: 6.6M minute-level records (640MB)
- **Timespan**: 2015-2025 (9+ years)
- **Exchanges**: 4 major cryptocurrency exchanges
- **Features**: OHLCV data with calculated midprice and rewards
- **Signals**: 15% actionable signals, 0.9% extreme events

## Training Results

- **Parameters**: 90K+ trainable parameters
- **Convergence**: Fast training (seconds per epoch)
- **Uncertainty**: Well-calibrated Bayesian predictions
- **Scalability**: Handles massive datasets efficiently

## File Structure

```
├── train_scalable.py       # Main training script
├── btc_downloader.py       # Data download utility
├── inference.py            # Model inference
├── simple_checkpoint.py    # Model checkpointing
├── muon_optimizer.py       # Custom optimizer
├── btc_training_fixed.csv  # Training dataset (640MB)
├── btc_minute_data/        # Raw exchange data
└── checkpoints/            # Saved models
```

## Requirements

- Python 3.11+
- PyTorch 2.6+
- Pyro-PPL 1.9+
- CCXT (for data download)
- pandas, numpy, matplotlib

## Status

**Beta Release (v0.5.0)** - Research preview with core functionality complete. Suitable for experimentation and research use.

## Contributing

This is a research project exploring Bayesian deep learning for financial time series. Contributions welcome for:

- Model architecture improvements
- Additional data sources
- Evaluation metrics
- Documentation and examples