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
                0., 1./np.sqrt(layer.in_features)).expand([layer.out_features, layer.in_features]).to_event(2))
            layer.bias = PyroSample(dist.Normal(0., 1.).expand(
                [layer.out_features]).to_event(1))

    def forward(self, x, y=None):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        mean = self.fc3(x)  # Already gives shape [batch_size, 1]
        sigma = pyro.sample("sigma", dist.LogNormal(0., 2.28733993e-03))  # Updated uncertainty prior
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean.squeeze(-1), sigma), obs=y)
        return mean

@torch.jit.script
def robust_scale(x):
    quantiles = torch.quantile(x, torch.tensor([0.75, 0.5, 0.25]))
    q75, median, q25 = quantiles[0], quantiles[1], quantiles[2]
    return (x - median) / (q75 - q25 + 1e-8)

@torch.jit.script
def preprocess_data(midprice, reward, window):
    midprice_scaled = robust_scale(midprice)
    reward_scaled = robust_scale(reward)
    
    seq_length = int(len(midprice_scaled)-int(window))
    
    X = torch.stack([midprice_scaled[i:i+int(window)] for i in range(seq_length)])
    Y = reward_scaled[int(window):]  # Align Y with X
    
    return X, Y.view(-1, 1)  # Ensure Y has shape [batch_size, 1]

def load_data(csv_file_path, window_size):
    df = pd.read_csv(csv_file_path)
    print(f"Read {len(df)} rows from CSV")
    midprice = torch.tensor(df['midprice'].values, dtype=torch.float32)
    reward = torch.tensor(df['reward'].values, dtype=torch.float32)
    window_tensor = torch.tensor(window_size, dtype=torch.int32)
    X, Y = preprocess_data(midprice, reward, window_tensor)
    return X, Y, midprice, reward

def train(X, Y, params):
    learning_rate = 4.43985584e-03  # Updated from CMA-ES
    hidden_dim = int(1.14429547e+02)  # Updated from CMA-ES, rounded
    batch_size = 256
    max_epochs = 30
    patience = 5

    X_train, X_val, Y_train, Y_val = train_test_split(X.numpy(), Y.numpy(), test_size=0.2)
    X_train = torch.from_numpy(X_train).float()
    X_val = torch.from_numpy(X_val).float()
    Y_train = torch.from_numpy(Y_train).float()
    Y_val = torch.from_numpy(Y_val).float()

    model = BayesianNN(X.shape[1], hidden_dim)
    guide = pyro.infer.autoguide.AutoDelta(model)
    optimizer = pyro_optim.AdamW({"lr": learning_rate, "weight_decay": 0.01})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    train_dataset = torch.utils.data.TensorDataset(X_train, Y_train)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    pyro.clear_param_store()
    best_loss = float('inf')
    no_improve = 0

    for epoch in range(max_epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            loss = svi.step(batch_x, batch_y.squeeze(-1))  # Pyro expects 1D target
            total_loss += loss

        val_loss = svi.evaluate_loss(X_val, Y_val.squeeze(-1))
        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if epoch % 5 == 0:
            print(f"Epoch {epoch}: Train Loss = {total_loss/len(train_loader):.4f}, Val Loss = {val_loss:.4f}")

    return model, guide

def plot_model(model, guide, X, midprice, reward, max_samples=2000):
    model.eval()
    plot_range = min(max_samples, len(X))

    with torch.no_grad():
        preds = Predictive(model, guide=guide, num_samples=100)(
            X[:plot_range])['obs']

    pred_mean = preds.mean(0)
    pred_std = preds.std(0)

    def normalize(x): return (x - x.min()) / (x.max() - x.min())
    pred_norm = normalize(pred_mean)
    reward_norm = normalize(reward[:plot_range])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    ax1.plot(midprice[:plot_range], color='tab:blue', label='Midprice')
    ax1.set_ylabel('Midprice')
    ax1.legend(loc='upper left')

    ax2.plot(pred_norm, 'r-', label='Predicted Reward')
    ax2.fill_between(range(len(pred_norm)), 
                     pred_norm - pred_std, 
                     pred_norm + pred_std,
                     color='orange', alpha=0.3, label='Uncertainty')
    ax2.plot(reward_norm, 'g-', label='True Reward')
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_ylabel('Normalized Reward')
    ax2.set_xlabel('Time Step')
    ax2.legend(loc='upper left')

    plt.suptitle(f'Model Predictions with Uncertainty (First {plot_range} Points)')
    plt.tight_layout()
    plt.show()

def main(csv_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Updated parameters from CMA-ES optimization
    window_size = int(9.99373703e+01)  # Window size, rounded to 100
    decay_factor = 3.00001754e+01  # Decay factor for rewards
    
    params = [4.43985584e-03,  # Learning rate
              2.28733993e-03,  # Uncertainty prior
              window_size,      # Window size
              1.14429547e+02,  # Hidden dim
              decay_factor]     # Decay factor
              
    print("Loading data...")
    X, Y, midprice, reward = load_data(csv_path, params[2])  # Using window_size
    print(f"Data loaded. X shape: {X.shape}, Y shape: {Y.shape}")
    print("Training model...")
    model, guide = train(X, Y, params)
    model.to(device)
    print("Plotting results...")
    plot_model(model, guide, X, midprice, reward)

if __name__ == "__main__":
    main('../../trading/discountedRewards/data/xbt-test.csv')