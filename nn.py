import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.distributions as dist
import numpy as np
import matplotlib.pyplot as plt


def choose_activation(encoded_value):
    return F.relu if encoded_value < 0.33 else torch.sigmoid if encoded_value < 0.66 else torch.tanh


class VariationalLinear(nn.Module):
    def __init__(self, in_features, out_features, bayesian=True):
        super().__init__()
        self.mean = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.rho = nn.Parameter(torch.full((out_features, in_features), -3.0))
        self.bayesian = bayesian

    def forward(self, x):
        sigma = torch.log1p(torch.exp(self.rho))
        weights = self.mean + sigma * \
            torch.randn_like(self.mean) if self.bayesian else self.mean
        return F.linear(x, weights)


class InnerProbabilisticNN(nn.Module):
    def __init__(self, input_dim, activation_index, bayesian=True):
        super().__init__()
        self.activation = choose_activation(activation_index)
        self.fc1 = VariationalLinear(input_dim, 100, bayesian)
        self.fc2 = VariationalLinear(100, 100, bayesian)
        self.fc3 = nn.Linear(100, 2)

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x[:, 0], torch.exp(x[:, 1].clamp(min=1e-7))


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
    plt.fill_between(x_plot, lower_bound, upper_bound,
                     color='pink', alpha=0.5, label='95% CI')
    plt.title('Probabilistic Bayesian Neural Network')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.show()


def train_model(params):
    epochs, learning_rate, activation_index, bayesian = map(int, params)
    x_data = np.linspace(0, 10, 1000).astype(np.float32)
    y_data, y_output = np.sin(x_data), np.cos(x_data)
    X = np.array([y_data[i: i + 250] for i in range(len(y_data) - 250)])
    y = y_output[250:]
    train_size = int(0.8 * len(X))
    X_train, X_test = torch.tensor(
        X[:train_size]), torch.tensor(X[train_size:])
    y_train, y_test = torch.tensor(
        y[:train_size]), torch.tensor(y[train_size:])
    train_loader = DataLoader(TensorDataset(
        X_train, y_train), batch_size=32, shuffle=True)
    model = InnerProbabilisticNN(250, activation_index, bayesian)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output_mean, output_variance = model(batch_x)
            nll = torch.mean((batch_y - output_mean) ** 2 / (2 *
                             output_variance) + 0.5 * torch.log(output_variance))
            kl_divergence = sum(dist.kl_divergence(dist.Normal(param, torch.log1p(torch.exp(
                param)).clamp(min=1e-7)), dist.Normal(0, 1)).sum() for param in model.parameters())
            loss = nll + kl_divergence / len(train_loader.dataset)
            if torch.isnan(loss):
                return None, None, None
            loss.backward()
            optimizer.step()
    return model, X_test, y_test


def fitness_function(params, train_model):
    model, X_test, y_test = train_model(params)
    if model is None:
        return float('inf')
    total_loss = 0
    with torch.no_grad():
        for batch_x, batch_y in DataLoader(TensorDataset(X_test, y_test), batch_size=32):
            output_mean, output_variance = model(batch_x)
            nll = torch.mean((batch_y - output_mean) ** 2 / (2 *
                             output_variance) + 0.5 * torch.log(output_variance))
            total_loss += nll.item()
    return total_loss


def main():
    # Good parameter values from a previous run
    good_params = [4.81737337e+01, 4.97660775e-04,
                   2.74097904e-01, 9.08892300e-01]

    # Initialize the model and print its architecture
    model = InnerProbabilisticNN(
        input_dim=250, activation_index=good_params[2], bayesian=bool(good_params[3]))
    print(model)

    # Train the model with the good parameters
    model, X_test, y_test = train_model(good_params)

    # Plot the best model
    if model is not None:
        plot_best_model(model, X_test, y_test)
    else:
        print("Model training was unsuccessful.")


if __name__ == "__main__":
    main()
