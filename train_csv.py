import time
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
import pyro.optim as pyro_optim
from pyro.infer import SVI, Trace_ELBO, Predictive
import torch.nn as nn


class BayesianNN(PyroModule):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc1 = PyroModule[nn.Linear](input_dim, hidden_dim)
        self.fc2 = PyroModule[nn.Linear](hidden_dim, hidden_dim)
        self.fc3 = PyroModule[nn.Linear](hidden_dim, 1)
        self.relu = nn.ReLU()

        self.fc1.weight = PyroSample(dist.Normal(
            0., 1. / np.sqrt(input_dim)).expand([hidden_dim, input_dim]).to_event(2))
        self.fc2.weight = PyroSample(dist.Normal(
            0., 1. / np.sqrt(hidden_dim)).expand([hidden_dim, hidden_dim]).to_event(2))
        self.fc3.weight = PyroSample(dist.Normal(
            0., 1. / np.sqrt(hidden_dim)).expand([1, hidden_dim]).to_event(2))

        self.fc1.bias = PyroSample(dist.Normal(
            0., 1.).expand([hidden_dim]).to_event(1))
        self.fc2.bias = PyroSample(dist.Normal(
            0., 1.).expand([hidden_dim]).to_event(1))
        self.fc3.bias = PyroSample(dist.Normal(0., 1.).expand([1]).to_event(1))

    def forward(self, x, y=None):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        mean = self.fc3(x).squeeze(-1)
        sigma = pyro.sample("sigma", dist.LogNormal(0., 0.5))
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, sigma), obs=y)
        return mean


@torch.jit.script
def robust_scale(x):
    q1, median, q3 = torch.quantile(x, torch.tensor([0.25, 0.5, 0.75]))
    return (x - median) / (q3 - q1 + 1e-8)


@torch.jit.script
def preprocess_data(midprice, reward, window: int):
    midprice_scaled = robust_scale(midprice)
    X = torch.stack([x - x[0] for x in midprice_scaled.unfold(0, window, 1)])
    Y = robust_scale(reward)[window-1:]
    return X, Y


def load_data(path, window):
    df = pd.read_csv(path)
    midprice = torch.tensor(df['midprice'].values, dtype=torch.float32)
    reward = torch.tensor(df['reward'].values, dtype=torch.float32)
    return *preprocess_data(midprice, reward, window), midprice, reward


def train(X, Y, params):
    model = BayesianNN(params[-1], params[3])
    guide = pyro.infer.autoguide.AutoDelta(model)
    adam = pyro_optim.Adam({"lr": params[0]})
    svi = SVI(model, guide, adam, loss=Trace_ELBO())

    pyro.clear_param_store()
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2)

    for epoch in range(10):
        loss = svi.step(X_train, Y_train)
        if epoch % 2 == 0:
            val_loss = svi.evaluate_loss(X_val, Y_val)
            print(
                f"Epoch {epoch}: Loss = {loss:.4f}, Val Loss = {val_loss:.4f}")

    return model, guide


def plot_model(model, guide, X, midprice, reward):
    model.eval()
    plot_range = min(1600, len(X))

    with torch.no_grad():
        preds = Predictive(model, guide=guide, num_samples=100)(
            X[:plot_range])['obs']

    pred_mean, pred_std = preds.mean(0), preds.std(0)
    def normalize(x): return (x - x.min()) / (x.max() - x.min())
    pred_norm, reward_norm = map(normalize, [pred_mean, reward[:plot_range]])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    ax1.plot(midprice[:plot_range], color='tab:blue', label='Midprice')
    ax1.set_ylabel('Midprice')
    ax1.legend(loc='upper left')

    ax2.plot(pred_norm, 'r-', label='Predicted Reward')
    ax2.fill_between(range(plot_range), pred_norm - pred_std, pred_norm +
                     pred_std, color='orange', alpha=0.3, label='Uncertainty')
    ax2.plot(reward_norm, 'g-', label='True Reward')
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_ylabel('Normalized Reward')
    ax2.set_xlabel('Time Step')
    ax2.legend(loc='upper left')

    plt.suptitle(
        f'Model Predictions with Uncertainty (First {plot_range} Points)')
    plt.tight_layout()
    plt.show()


def main(csv_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = [0.01, 0, 1024, 1024, 160]

    X, Y, midprice, reward = load_data(csv_path, params[-1])

    start = time.time()
    model, guide = train(X, Y, params)
    model.to(device)
    print(f"Training time: {time.time() - start:.2f}s")

    plot_model(model, guide, X, midprice, reward)

if __name__ == "__main__":
    main('../../trading/discountedRewards/data/xbt-test.csv')
