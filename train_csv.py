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

class BayesianNN(PyroModule):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc1 = PyroModule[nn.Linear](input_dim, hidden_dim)
        self.fc2 = PyroModule[nn.Linear](hidden_dim, hidden_dim)
        self.fc3 = PyroModule[nn.Linear](hidden_dim, 1)
        self.relu = nn.ReLU()

        for layer in [self.fc1, self.fc2, self.fc3]:
            layer.weight = PyroSample(dist.Normal(
                0., 1. / np.sqrt(layer.in_features)).expand([layer.out_features, layer.in_features]).to_event(2))
            layer.bias = PyroSample(dist.Normal(0., 1.).expand(
                [layer.out_features]).to_event(1))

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
    quantiles = torch.quantile(x, torch.tensor([0.25, 0.5, 0.75]))
    q1, median, q3 = quantiles[0], quantiles[1], quantiles[2]
    return (x - median) / (q3 - q1 + 1e-8)

@torch.jit.script
def preprocess_data(midprice: torch.Tensor, reward: torch.Tensor, window: int):
    midprice_scaled = robust_scale(midprice)
    X = torch.stack([x - x[0] for x in midprice_scaled.unfold(0, window, 1)])
    Y = robust_scale(reward)[window-1:]
    return X, Y


def train(X, Y, params):
    learning_rate = float(params[0])
    hidden_dim = int(params[3])
    window_size = int(params[4])
    batch_size = 64

    input_size = X.shape[1]  # Use actual input dimension from data
    model = BayesianNN(input_size, hidden_dim)
    guide = pyro.infer.autoguide.AutoDelta(model)
    optimizer = pyro_optim.AdamW({"lr": learning_rate, "weight_decay": 0.01})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    dataset = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True)

    pyro.clear_param_store()
    num_epochs = 100

    for epoch in range(num_epochs):
        total_loss = 0
        for batch_x, batch_y in dataloader:
            loss = svi.step(batch_x, batch_y)
            total_loss += loss

        if epoch % 10 == 0:
            val_loss = svi.evaluate_loss(X, Y)
            print(
                f"Epoch {epoch}: Loss = {total_loss/len(dataloader):.4f}, Val Loss = {val_loss:.4f}")

    return model, guide


def load_data(csv_file_path, window_size):
    df = pd.read_csv(csv_file_path)
    midprice = torch.tensor(df['midprice'].values, dtype=torch.float32)
    reward = torch.tensor(df['reward'].values, dtype=torch.float32)

    # Ensure X has shape [num_samples, window_size]
    X = torch.stack([midprice[i:i+window_size]
                    for i in range(len(midprice)-window_size)])
    Y = reward[window_size:]

    return X, Y, midprice, reward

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

    model, guide = train(X, Y, params)
    model.to(device)

    plot_model(model, guide, X, midprice, reward)

if __name__ == "__main__":
    main('../../trading/discountedRewards/data/xbt-test.csv')
