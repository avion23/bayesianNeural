import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

def choose_activation(encoded_value):
    """Choose activation function based on the encoded value."""
    return F.relu if encoded_value < 0.33 else torch.sigmoid if encoded_value < 0.66 else torch.tanh


class SimpleNN(nn.Module):
    """A simple Multilayer Perceptron (MLP) model."""

    def __init__(self, input_dim, activation_index):
        super().__init__()
        self.activation = choose_activation(activation_index)
        self.fc1 = nn.Linear(input_dim, 100)
        self.fc2 = nn.Linear(100, 100)
        self.fc3 = nn.Linear(100, 1)  # Output layer for regression

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        return self.fc3(x).squeeze()


def plot_model(model, X_test, y_test):
    """Plot the model predictions against the true data, similar to plot_best_model."""
    predictions = []
    with torch.no_grad():
        for batch_x in DataLoader(TensorDataset(X_test, y_test), batch_size=32):
            output = model(batch_x[0])
            predictions.extend(output.numpy())
    prediction = np.array(predictions).flatten()
    x_plot = np.linspace(0, 10, len(prediction)).astype(np.float32)
    x_data = np.linspace(0, 10, 1000).astype(np.float32)
    y_data = np.sin(x_data)
    plt.figure(figsize=(14, 7))
    plt.plot(x_data, y_data, label='Input Data (sin)', color='green')
    plt.scatter(x_plot, prediction, label='Predicted Outputs', color='red')
    plt.title('Simple MLP Neural Network')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.show()

def train_model(params):
    """Adapted train_model function to accept a params list."""
    epochs, learning_rate, activation_index, _ = params  # Ignoring bayesian flag for non-Bayesian model
    epochs, learning_rate, activation_index = int(
        epochs), float(learning_rate), float(activation_index)

    x_data = np.linspace(0, 10, 1000).astype(np.float32)
    y_data = np.sin(x_data)
    X = np.array([y_data[i: i + 250] for i in range(len(y_data) - 250)])
    y = y_data[250:]
    train_size = int(0.8 * len(X))
    X_train, X_test = torch.tensor(
        X[:train_size]), torch.tensor(X[train_size:])
    y_train, y_test = torch.tensor(
        y[:train_size]), torch.tensor(y[train_size:])
    train_loader = DataLoader(TensorDataset(
        X_train, y_train), batch_size=32, shuffle=True)

    model = SimpleNN(250, activation_index)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = F.mse_loss(output, batch_y)
            loss.backward()
            optimizer.step()
    return model, X_test, y_test

def main():
    """Main function to initialize, train the model, and plot results, using the adapted interface."""
    # Good parameter values from a previous run
    # Adding a dummy bayesian flag for compatibility
    good_params = [50, 0.001, 0.5, 1]

    # Train the model with the good parameters
    model, X_test, y_test = train_model(good_params)

    # Plot the best model predictions, using the adapted plot function
    if model is not None:
        plot_model(model, X_test, y_test)
    else:
        print("Model training was unsuccessful.")

if __name__ == "__main__":
    main()
