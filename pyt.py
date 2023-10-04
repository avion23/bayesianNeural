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

# Define the Variational Linear layer
class VariationalLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(VariationalLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.mean = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.rho = nn.Parameter(torch.full((out_features, in_features), -3.0, dtype=torch.float32))
        
    def forward(self, x):
        sigma = torch.log1p(torch.exp(self.rho))
        weights = self.mean + sigma * torch.randn_like(self.mean)
        return F.linear(x, weights)

# Define the model class
class ProbabilisticNN_VI:
    def __init__(self, n_samples=1000, window=250, epochs=500, batch_size=32, learning_rate=1e-3):
        self.n_samples = n_samples
        self.window = window
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self._prepare_data()
        self.model = self._build_model()

    def _prepare_data(self):
        x_data = np.linspace(0, 10, self.n_samples).astype(np.float32)
        y_data = np.sin(x_data).astype(np.float32)
        y_output = np.cos(x_data).astype(np.float32)
        X = np.array([y_data[i: i + self.window] for i in range(len(y_data) - self.window)])
        y = y_output[self.window:]
        train_size = int(0.8 * len(X))
        self.X_train, self.X_test = torch.tensor(X[:train_size]), torch.tensor(X[train_size:])
        self.y_train, self.y_test = torch.tensor(y[:train_size]), torch.tensor(y[train_size:])
        train_dataset = TensorDataset(self.X_train, self.y_train)
        test_dataset = TensorDataset(self.X_test, self.y_test)
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)

    def _build_model(self):
        class ProbabilisticBNN_VI(nn.Module):
            def __init__(self, input_dim):
                super(ProbabilisticBNN_VI, self).__init__()
                self.fc1 = VariationalLinear(input_dim, 100)
                self.fc2 = VariationalLinear(100, 100)
                self.fc3 = nn.Linear(100, 2)

            def forward(self, x):
                x = F.relu(self.fc1(x))
                x = F.relu(self.fc2(x))
                x = self.fc3(x)
                return x[:, 0], torch.exp(x[:, 1].clamp(min=1e-7))

        input_dim = self.window
        return ProbabilisticBNN_VI(input_dim)

    def train(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        for epoch in range(self.epochs):
            for batch_x, batch_y in self.train_loader:
                optimizer.zero_grad()
                output_mean, output_variance = self.model(batch_x)
                negative_log_likelihood = torch.mean((batch_y - output_mean) ** 2 / (2 * output_variance) + 0.5 * torch.log(output_variance))
                kl_divergence = 0
                for name, param in self.model.named_parameters():
                    if 'mean' in name or 'rho' in name:
                        kl_divergence += dist.kl_divergence(dist.Normal(param, torch.log1p(torch.exp(param)).clamp(min=1e-7)), dist.Normal(0, 1)).sum()
                loss = negative_log_likelihood + kl_divergence / len(self.train_loader.dataset)
                loss.backward()
                optimizer.step()

    def plot(self):
        self.model.eval()
        means = []
        variances = []
        with torch.no_grad():
            for batch_x, _ in self.test_loader:
                output_mean, output_variance = self.model(batch_x)
                means.extend(output_mean.numpy())
                variances.extend(output_variance.numpy())

        prediction_mean = np.array(means).flatten()
        prediction_stddev = np.sqrt(np.array(variances).flatten())
        upper_bound = prediction_mean + 1.96 * prediction_stddev
        lower_bound = prediction_mean - 1.96 * prediction_stddev

        x_plot = np.linspace(0, 10, len(prediction_mean)).astype(np.float32)
        x_data = np.linspace(0, 10, self.n_samples).astype(np.float32)
        y_data = np.sin(x_data).astype(np.float32)
        y_output = np.cos(x_data).astype(np.float32)

        plt.figure(figsize=(14, 7))
        plt.plot(x_data[self.window:], y_data[self.window:], label='Input Data (sin)', color='green')
        plt.plot(x_data[self.window:], y_output[self.window:], label='True Output Data (cos)', color='blue')
        plt.scatter(x_plot, prediction_mean, label='Predicted Means', color='red')
        plt.fill_between(x_plot, lower_bound, upper_bound, color='pink', alpha=0.5, label='95% CI')
        plt.title('Probabilistic Bayesian Neural Network with Variational Inference')
        plt.xlabel('Time')
        plt.ylabel('Value')
        plt.legend()
        plt.show()

# Usage
nn_model_vi = ProbabilisticNN_VI()
nn_model_vi.train()
nn_model_vi.plot()
