import time
import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
import pyro.optim as pyro_optim
from pyro.infer import SVI, Trace_ELBO
import numpy as np
import matplotlib.pyplot as plt


class BayesianNN(PyroModule):
    def __init__(self, input_dim, neuron_size, activation='relu'):
        super(BayesianNN, self).__init__()
        activations = {'relu': nn.ReLU(), 'sigmoid': nn.Sigmoid(),
                       'tanh': nn.Tanh()}
        self.activation = activations[activation]
        self.fc1 = PyroModule[nn.Linear](input_dim, neuron_size)
        self.fc1.weight = PyroSample(dist.Normal(0., 1.).expand(
            [neuron_size, input_dim]).to_event(2))
        self.fc1.bias = PyroSample(dist.Normal(
            0., 10.).expand([neuron_size]).to_event(1))
        self.fc2 = PyroModule[nn.Linear](neuron_size, neuron_size)
        self.fc2.weight = PyroSample(dist.Normal(0., 1.).expand(
            [neuron_size, neuron_size]).to_event(2))
        self.fc2.bias = PyroSample(dist.Normal(
            0., 10.).expand([neuron_size]).to_event(1))
        self.fc3 = PyroModule[nn.Linear](neuron_size, 1)
        self.fc3.weight = PyroSample(dist.Normal(
            0., 1.).expand([1, neuron_size]).to_event(2))
        self.fc3.bias = PyroSample(
            dist.Normal(0., 10.).expand([1]).to_event(1))

    def forward(self, x, y=None):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        mean = self.fc3(x).squeeze(-1)
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, 1), obs=y)
        return mean

def generate_data(window_size, total_points=1000):
    x_data = np.linspace(0, 2 * np.pi, total_points, dtype=np.float32)
    X = np.array([x_data[i:i+window_size]
                 for i in range(len(x_data)-window_size+1)])
    y = np.cos(X[:, -1])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def train_model(params, device):
    learning_rate, activation, batch_size, neuron_size = params
    window_size = 16
    X, y = generate_data(window_size)
    X, y = X.to(device), y.to(device)
    model = BayesianNN(window_size, int(neuron_size), activation).to(device)
    guide = pyro.infer.autoguide.AutoDiagonalNormal(model)
    optimizer = pyro_optim.Adam({"lr": learning_rate})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())
    pyro.clear_param_store()
    for epoch in range(2000):
        loss = svi.step(X, y.squeeze(-1))
    return model, guide


def plot_model(model, guide, device, window_size=16):
    x_plot = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X_plot = np.array([x_plot[i:i+window_size]
                      for i in range(len(x_plot)-window_size+1)])
    X_plot_tensor = torch.tensor(X_plot, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        predictive = pyro.infer.Predictive(
            model, guide=guide, num_samples=100, return_sites=("obs",))
        sampled_preds = predictive(X_plot_tensor)['obs']
        pred_mean = sampled_preds.mean(0)
        pred_std = sampled_preds.std(0)
    plt.figure(figsize=(10, 5))
    plt.plot(x_plot[window_size-1:], np.cos(x_plot)
             [window_size-1:], 'g-', label='True Data (cos)')
    plt.plot(x_plot[window_size-1:], pred_mean.cpu().numpy(),
             'r-', label='Predicted Mean')
    plt.fill_between(x_plot[window_size-1:], pred_mean.cpu().numpy() - pred_std.cpu().numpy(),
                     pred_mean.cpu().numpy() + pred_std.cpu().numpy(), color='orange', alpha=0.5, label='Uncertainty')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Bayesian Neural Network Predictions with Uncertainty')
    plt.show()

def main():
    device = torch.device("cpu")
    params = [0.001, 'relu', 32, 40]
    start_time = time.time()
    model, guide = train_model(params, device)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    plot_model(model, guide, device)

if __name__ == "__main__":
    main()
