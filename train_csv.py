import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive
from nn import BayesianNN
import logging

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s: %(message)s')


def log_gradients(model, epoch, batch_idx):
    """Log gradient statistics for each parameter"""
    if epoch % 5 == 0 and batch_idx == 0:
        grad_stats = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_stats[name] = f"norm={param.grad.norm().item():.3f}"
        if grad_stats:
            logging.debug(f"Gradients: {grad_stats}")


def log_parameter_stats(model, epoch):
    """Log parameter statistics"""
    if epoch % 5 == 0:
        param_stats = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                param_stats[name] = f"mean={param.abs().mean().item():.3f}"
        logging.debug(f"Parameters: {param_stats}")


def log_prediction_stats(preds, y, batch_idx):
    """Log prediction statistics"""
    if batch_idx % 100 == 0:
        with torch.no_grad():
            error = (preds - y).abs()
            logging.debug(
                f"Batch {batch_idx}: error={error.mean().item():.5f}, "
                f"pred=[{preds.mean().item():.5f}±{preds.std().item():.5f}]"
            )

@torch.jit.script
def scale_window(x):
    mean = x.mean()
    std = x.std()
    return (x - mean) / (std + 1e-8)


@torch.jit.script
def preprocess_data(midprice: torch.Tensor, reward: torch.Tensor, window: torch.Tensor):
    seq_length = int(len(midprice) - int(window))
    windows = torch.stack([midprice[i:i+int(window)] for i in range(seq_length)])
    X = torch.stack([scale_window(w) for w in windows])
    Y = reward[int(window):]
    Y_mean = Y.mean()
    Y_std = Y.std()
    Y_scaled = (Y - Y_mean) / (Y_std + 1e-8)
    return X, Y_scaled, Y_mean, Y_std

def load_data(csv_file_path, window_size):
    logging.info(f"Loading {csv_file_path}, window={window_size}")
    df = pd.read_csv(csv_file_path)
    midprice = torch.tensor(df['midprice'].values, dtype=torch.float32)
    reward = torch.tensor(df['reward'].values, dtype=torch.float32)
    X, Y, Y_mean, Y_std = preprocess_data(midprice, reward, torch.tensor(window_size))

    logging.debug(
        f"Data: X={X.shape}, Y: mean={Y_mean:.5f}, std={Y_std:.5f}, "
        f"range=[{Y.min():.5f}, {Y.max():.5f}]"
    )
    return X, Y, midprice, reward, Y_mean, Y_std

def train(X, Y, params):
    learning_rate, hidden_dim, _ = params
    model = BayesianNN(X.shape[1], int(hidden_dim))
    guide = pyro.infer.autoguide.AutoDelta(model)
    optimizer = pyro.optim.Adam({"lr": learning_rate})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2)
    train_dataset = torch.utils.data.TensorDataset(X_train, Y_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)

    pyro.clear_param_store()
    best_loss = float('inf')
    patience = 15  # Increased from 7
    no_improve = 0
    threshold = 0.999  # Less aggressive early stopping

    for epoch in range(50):  # Increased max epochs
        model.train()
        total_loss = 0
        pred_stds = []  # Track prediction variance
        
        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            loss = svi.step(batch_x, batch_y)
            total_loss += loss

            # Log periodically
            if batch_idx % 100 == 0:
                log_gradients(model, epoch, batch_idx)
                with torch.no_grad():
                    preds = model(batch_x)
                    pred_stds.append(preds.std().item())
                    log_prediction_stats(preds, batch_y, batch_idx)

        avg_loss = total_loss/len(train_loader)
        avg_pred_std = np.mean(pred_stds)

        model.eval()
        with torch.no_grad():
            val_loss = svi.evaluate_loss(X_val, Y_val)
            val_preds = model(X_val)
            val_error = (val_preds - Y_val).abs().mean()
            val_std = val_preds.std().item()

        log_parameter_stats(model, epoch)
        
        logging.info(
            f"Epoch {epoch:3d} | Train: {avg_loss:.5f} | "
            f"Val: {val_loss:.5f} | Error: {val_error:.5f} | "
            f"Pred σ: {avg_pred_std:.5f}/{val_std:.5f}"
        )

        if val_loss < best_loss * threshold:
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
        
        logging.debug(f"Predictions: mean=[{pred_mean.min():.5f}, {pred_mean.max():.5f}], "
                      f"avg_std={pred_std.mean():.5f}")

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
    window_size = 128
    params = [0.005, 512, window_size]  # Updated hidden_dim to 512
    X, Y, midprice, reward, Y_mean, Y_std = load_data(csv_path, window_size)
    model, guide = train(X, Y, params)
    plot_model(model, guide, X, midprice, reward, Y_mean, Y_std)

if __name__ == "__main__":
    main()