# Full Code with Variational Inference for Bayesian Neural Network
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.distributions as dist
import numpy as np
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)

class VariationalLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mean = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.rho = nn.Parameter(torch.full((out_features, in_features), -3.0))
    def forward(self, x):
        sigma = torch.log1p(torch.exp(self.rho))
        weights = self.mean + sigma * torch.randn_like(self.mean)
        return F.linear(x, weights)

# Inner Model Class
class InnerProbabilisticNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = VariationalLinear(input_dim, 100)
        self.fc2 = VariationalLinear(100, 100)
        self.fc3 = nn.Linear(100, 2)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x[:, 0], torch.exp(x[:, 1].clamp(min=1e-7))

# Outer Model Class
class ProbabilisticNN:
    def __init__(self, n_samples=1000, window=250, epochs=100, batch_size=32, learning_rate=1e-3):
        self.epochs, self.learning_rate = epochs, learning_rate
        x_data = np.linspace(0, 10, n_samples).astype(np.float32)
        y_data, y_output = np.sin(x_data), np.cos(x_data)
        X = np.array([y_data[i: i + window] for i in range(len(y_data) - window)])
        y = y_output[window:]
        train_size = int(0.8 * len(X))
        X_train, X_test = torch.tensor(X[:train_size]), torch.tensor(X[train_size:])
        y_train, y_test = torch.tensor(y[:train_size]), torch.tensor(y[train_size:])
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        self.model = InnerProbabilisticNN(window)
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Training
        for epoch in range(epochs):
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                output_mean, output_variance = self.model(batch_x)
                nll = torch.mean((batch_y - output_mean) ** 2 / (2 * output_variance) + 0.5 * torch.log(output_variance))
                kl_divergence = 0
                for param in self.model.parameters():
                    kl_divergence += dist.kl_divergence(dist.Normal(param, torch.log1p(torch.exp(param)).clamp(min=1e-7)), dist.Normal(0, 1)).sum()
                loss = nll + kl_divergence / len(train_loader.dataset)
                loss.backward()
                optimizer.step()
                
        # Plotting
        means, variances = [], []
        with torch.no_grad():
            for batch_x, _ in DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size):
                output_mean, output_variance = self.model(batch_x)
                means.extend(output_mean.numpy())
                variances.extend(output_variance.numpy())
        prediction_mean = np.array(means).flatten()
        prediction_stddev = np.sqrt(np.array(variances).flatten())
        upper_bound = prediction_mean + 1.96 * prediction_stddev
        lower_bound = prediction_mean - 1.96 * prediction_stddev
        x_plot = np.linspace(0, 10, len(prediction_mean)).astype(np.float32)
        plt.figure(figsize=(14, 7))
        plt.plot(x_data, y_data, label='Input Data (sin)', color='green')
        plt.plot(x_data, y_output, label='True Output Data (cos)', color='blue')
        plt.scatter(x_plot, prediction_mean, label='Predicted Means', color='red')
        plt.fill_between(x_plot, lower_bound, upper_bound, color='pink', alpha=0.5, label='95% CI')
        plt.title('Probabilistic Bayesian Neural Network')
        plt.xlabel('Time')
        plt.ylabel('Value')
        plt.legend()
        plt.show()

# Usage
nn_model_vi = ProbabilisticNN()
nn_model_vi.train()
nn_model_vi.plot()