import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.distributions as dist
import numpy as np
import matplotlib.pyplot as plt
import logging
import cma

logging.basicConfig(level=logging.INFO)

def activation_function_dispatcher(encoded_value):
    if 0 <= encoded_value < 0.33:
        return F.relu
    elif 0.33 <= encoded_value < 0.66:
        return torch.sigmoid
    else:
        return torch.tanh

class VariationalLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mean = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.rho = nn.Parameter(torch.full((out_features, in_features), -3.0))

    def forward(self, x):
        sigma = torch.log1p(torch.exp(self.rho))
        weights = self.mean + sigma * torch.randn_like(self.mean)
        return F.linear(x, weights)

class InnerProbabilisticNN(nn.Module):
    def __init__(self, input_dim, activation):
        super().__init__()
        self.fc1 = VariationalLinear(input_dim, 100)
        self.fc2 = VariationalLinear(100, 100)
        self.fc3 = nn.Linear(100, 2)
        self.activation = activation

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x[:, 0], torch.exp(x[:, 1].clamp(min=1e-7))

def train_model(params):
    epochs, learning_rate, activation_encoded = params
    epochs = int(epochs)
    activation = activation_function_dispatcher(activation_encoded)
    logging.info(f"Training with epochs: {epochs}, learning_rate: {learning_rate}, activation: {activation}")
    x_data = np.linspace(0, 10, 1000).astype(np.float32)
    y_data, y_output = np.sin(x_data), np.cos(x_data)
    X = np.array([y_data[i: i + 250] for i in range(len(y_data) - 250)])
    y = y_output[250:]
    train_size = int(0.8 * len(X))
    X_train, X_test = torch.tensor(X[:train_size]), torch.tensor(X[train_size:])
    y_train, y_test = torch.tensor(y[:train_size]), torch.tensor(y[train_size:])
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    model = InnerProbabilisticNN(250, activation)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output_mean, output_variance = model(batch_x)
            nll = torch.mean((batch_y - output_mean) ** 2 / (2 * output_variance) + 0.5 * torch.log(output_variance))
            kl_divergence = 0
            for param in model.parameters():
                kl_divergence += dist.kl_divergence(dist.Normal(param, torch.log1p(torch.exp(param)).clamp(min=1e-7)), dist.Normal(0, 1)).sum()
            loss = nll + kl_divergence / len(train_loader.dataset)
            if torch.isnan(loss):
                logging.info('Loss is NaN. Exiting...')
                return None, None, None
            loss.backward()
            optimizer.step()

    return model, X_test, y_test

def fitness_function(params):
    model, _, _ = train_model(params)
    performance = np.random.rand()
    return -performance

def plot_best_model(model, X_test, y_test):
    means, variances = [], []
    with torch.no_grad():
        for batch_x in DataLoader(TensorDataset(X_test, y_test), batch_size=32):
            output_mean, output_variance = model(batch_x[0])
            means.extend(output_mean.numpy())
            variances.extend(output_variance.numpy())
    prediction_mean = np.array(means).flatten()
    prediction_stddev = np.sqrt(np.array(variances).flatten())
    upper_bound = prediction_mean + 1.96 * prediction_stddev
    lower_bound = prediction_mean - 1.96 * prediction_stddev
    x_plot = np.linspace(0, 10, len(prediction_mean)).astype(np.float32)
    x_data = np.linspace(0, 10, 1000).astype(np.float32)
    y_data, y_output = np.sin(x_data), np.cos(x_data)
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

initial_guess = [100, 1e-4, 0.5]
initial_stddev = 0.5
cma_stds = [50, 1e-4, 0.2]
bounds = [[10, 1e-9, 0], [1000, 1e-3, 1]]

es = cma.CMAEvolutionStrategy(initial_guess, initial_stddev, {'bounds': bounds, 'CMA_stds': cma_stds})
es.optimize(fitness_function, iterations=5000)
optimized_params = es.result.xbest
best_model, X_test, y_test = train_model(optimized_params)
if best_model is not None:
    plot_best_model(best_model, X_test, y_test)
    logging.info(f"Best Parameters: {optimized_params}")
else:
    logging.info("Training was unsuccessful.")
