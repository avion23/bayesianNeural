from sklearn.model_selection import train_test_split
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


class BayesianLayer(PyroModule):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        input_dim = int(input_dim)
        output_dim = int(output_dim)
        self.fc = PyroModule[nn.Linear](input_dim, output_dim)
        self.fc.weight = PyroSample(dist.Normal(0., 1.).expand(
            [output_dim, input_dim]).to_event(2))
        self.fc.bias = PyroSample(dist.Normal(
            0., 10.).expand([output_dim]).to_event(1))
        self.sigma = PyroSample(dist.LogNormal(
            0., 1.).expand([output_dim]).to_event(1))

    def forward(self, x):
        return self.fc(x)

class BayesianNN(PyroModule):
    def __init__(self, input_dim, neuron_size, activation=0):
        super().__init__()
        self.layer1 = BayesianLayer(input_dim, neuron_size)
        self.layer2 = BayesianLayer(neuron_size, neuron_size)
        self.layer3 = BayesianLayer(neuron_size, 1)
        self.activations = {
            0: nn.ReLU(),
            1: nn.Sigmoid(),
            2: nn.Tanh()
        }
        self.activation = self.activations[int(activation)]

    def forward(self, x, y=None):
        x = self.activation(self.layer1(x))
        x = self.activation(self.layer2(x))
        mean = self.layer3(x).squeeze(-1)
        sigma = self.layer3.sigma
        if sigma.dim() == 1 and mean.dim() > 1:
            sigma = sigma.unsqueeze(0).expand(mean.shape)
        with pyro.plate("data", size=x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, sigma), obs=y)
        return mean

def generate_data(window_size, total_points=1000):
    x_data = np.linspace(0, 2 * np.pi, total_points, dtype=np.float32)
    X = np.array([x_data[i:i+window_size]
                 for i in range(len(x_data)-window_size+1)])
    y = np.cos(X[:, -1])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def plot_model(model, guide):
    window_size = 16
    x_plot = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X_plot = np.array([x_plot[i:i+window_size]
                      for i in range(len(x_plot)-window_size+1)])
    X_plot_tensor = torch.tensor(X_plot, dtype=torch.float32)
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
    plt.plot(x_plot[window_size-1:], pred_mean.numpy(),
             'r-', label='Predicted Mean')
    plt.fill_between(x_plot[window_size-1:], pred_mean.numpy() - pred_std.numpy(),
                     pred_mean.numpy() + pred_std.numpy(), color='orange', alpha=0.5, label='Uncertainty')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Bayesian Neural Network Predictions with Uncertainty')
    plt.show()


def train_model(X, Y, params, test_size=0.2):
    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=test_size)

    learning_rate, activation, batch_size, neuron_size, window_size = params
    model = BayesianNN(window_size, int(neuron_size), activation)
    guide = pyro.infer.autoguide.AutoDelta(model)
    optimizer = pyro_optim.AdamW({"lr": learning_rate})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    pyro.clear_param_store()
    num_epochs = 1000
    for epoch in range(num_epochs):
        loss = svi.step(X_train, Y_train.squeeze(-1))

        if epoch % (num_epochs // 10) == 0:
            val_loss = svi.evaluate_loss(X_val, Y_val.squeeze(-1))
            print(
                f"Epoch {epoch}: Training Loss: {loss}, Validation Loss: {val_loss}")
    return model, guide

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_size = 16
    params = [0.01, 0.2, 512, 20, window_size]
    X, Y = generate_data(window_size)
    start_time = time.time()
    model, guide = train_model(X, Y, params)
    model.to(device)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    plot_model(model, guide)


if __name__ == "__main__":
    main()
