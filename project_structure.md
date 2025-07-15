# BTC Delayed Rewards BNN Project Structure

## Core Files

### Training & Models
- `train_scalable.py` - Main BNN training script with scalable architecture
- `muon_optimizer.py` - Custom Muon optimizer implementation
- `nn.py` - Neural network base classes
- `uncertainty.py` - Uncertainty quantification utilities

### Data Management
- `btc_downloader.py` - Comprehensive BTC data downloader with resumability
- `data_manager.py` - Data processing and management utilities
- `simple_checkpoint.py` - Model checkpointing system

### Evaluation & Analysis
- `inference.py` - Model inference with uncertainty quantification
- `evaluate.py` - Model evaluation metrics and analysis
- `evolve.py` - Evolutionary optimization for hyperparameters

### Utilities
- `run_overnight_download.sh` - Automated overnight data download script

## Data Directories

### Raw Data
- `btc_minute_data/` - Raw minute-level BTC data from multiple exchanges
- `btc_data/` - Processed BTC datasets

### Training Data
- `btc_training_fixed.csv` - Final training dataset (6.6M records, 640MB)

### Model Checkpoints
- `checkpoints/` - Saved model states and training checkpoints

## Key Features

### Data Pipeline
- Multi-exchange BTC data aggregation (Binance, Coinbase, Kraken, OKX)
- 6.6M minute-level records spanning 2015-2025
- Extreme market moves preserved (including 38% COVID crash)
- Delayed reward signals for 60-minute prediction horizon

### Model Architecture
- Scalable Bayesian Neural Network (BNN) with PyroModule
- Multi-scale temporal convolutions (3, 7, 15 minute kernels)
- Hierarchical Student-t priors for robust uncertainty
- Adaptive pooling for window-size independence

### Training Features
- Resumable training with comprehensive checkpointing
- Muon optimizer with matrix orthogonalization
- Variational inference with AutoDiagonalNormal guide
- Scalable batch processing for large datasets

## Usage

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

## Requirements
- Python 3.11+
- PyTorch 2.6+
- Pyro-PPL 1.9+
- CCXT (for data download)
- pandas, numpy, matplotlib