import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
import pyro.optim as pyro_optim
from pyro.infer import SVI, Trace_ELBO, Predictive
from nn import BayesianNN
import logging

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s %(levelname)s: %(message)s'
)

@torch.jit.script
def scale_window(x):
    mean = x.mean()
    std = x.std()
    return (x - mean) / (std + 1e-8)

@torch.jit.script
def preprocess_data(midprice: torch.Tensor, reward: torch.Tensor, window: torch.Tensor):
    seq_length = int(len(midprice) - int(window))
    windows = torch.stack([midprice[i:i+int(window)]
                          for i in range(seq_length)])
    
    X = torch.stack([scale_window(w) for w in windows])
    Y = reward[int(window):]
    Y_mean = Y.mean()
    Y_std = Y.std()
    Y_scaled = (Y - Y_mean) / (Y_std + 1e-8)
    
    logging.debug(f"Data: X={X.shape}, Y: mean={Y_mean:.5f}, std={Y_std:.5f}, range=[{Y.min():.5f}, {Y.max():.5f}]")
    return X, Y_scaled, Y_mean, Y_std

def load_data(csv_file_path, window_size):
    logging.info(f"Loading {csv_file_path}, window={window_size}")
    df = pd.read_csv(csv_file_path)
    midprice = torch.tensor(df['midprice'].values, dtype=torch.float32)
    reward = torch.tensor(df['reward'].values, dtype=torch.float32)
    X, Y, Y_mean, Y_std = preprocess_data(midprice, reward, torch.tensor(window_size))
    return X, Y, midprice, reward, Y_mean, Y_std

def train(X, Y, params):
    learning_rate, hidden_dim, _ = params
    model = BayesianNN(X.shape[1], int(hidden_dim))
    guide = pyro.infer.autoguide.AutoDelta(model)
    optimizer = pyro_optim.Adam({"lr": learning_rate})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.debug(f"Network params={total_params}, samples={X.shape[0]}, ratio={total_params/X.shape[0]:.3f}")
    
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2)
    train_dataset = torch.utils.data.TensorDataset(X_train, Y_train)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=128, shuffle=True)

    pyro.clear_param_store()
    best_loss = float('inf')
    patience = 7
    no_improve = 0

    for epoch in range(30):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            loss = svi.step(batch_x, batch_y)
            total_loss += loss

        avg_loss = total_loss/len(train_loader)
        val_loss = svi.evaluate_loss(X_val, Y_val)
        
        if epoch % 5 == 0:
            param_stats = {name: p.abs().mean().item() for name, p in model.named_parameters() if p.requires_grad}
            logging.debug(f"Param means: {param_stats}")
        
        logging.info(f"Epoch {epoch:3d} | Train: {avg_loss:.5f} | Val: {val_loss:.5f}")

        if val_loss < best_loss * 0.995:
            best_loss = val_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logging.info(f"Early stop epoch {epoch}")
                break

    return model, guide

def plot_model(model, guide, X, midprice, reward, Y_mean, Y_std, max_samples=2000):
    model.eval()
    plot_range = min(max_samples, len(X))

    with torch.no_grad():
        predictive = Predictive(model, guide=guide, num_samples=100)
        preds = predictive(X[:plot_range])['obs']
        pred_mean = preds.mean(0)
        pred_std = preds.std(0)
        pred_mean = pred_mean * (Y_std + 1e-8) + Y_mean
        pred_std = pred_std * (Y_std + 1e-8)
        
        logging.debug(f"Predictions: mean=[{pred_mean.min():.5f}, {pred_mean.max():.5f}], avg_std={pred_std.mean():.5f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    ax1.plot(midprice[:plot_range], color='blue', label='Price')
    ax1.legend()

    ax2.plot(pred_mean, 'r-', label='Predicted Reward')
    ax2.fill_between(range(len(pred_mean)),
                     pred_mean - pred_std,
                     pred_mean + pred_std,
                     color='red', alpha=0.2)
    ax2.plot(reward[:plot_range], 'g-', label='True Reward', alpha=0.5)
    ax2.legend()
    plt.show()

def main(csv_path='../../trading/discountedRewards/data/xbt-test.csv'):
    window_size = 100
    params = [0.005, 128, window_size]  # [lr, hidden_dim, window_size]
    X, Y, midprice, reward, Y_mean, Y_std = load_data(csv_path, window_size)
    model, guide = train(X, Y, params)
    plot_model(model, guide, X, midprice, reward, Y_mean, Y_std)

if __name__ == "__main__":
    main()