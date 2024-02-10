import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy


class SimpleNN(nn.Module):
    def __init__(self, input_dim, neuron_size, activation_index):
        super(SimpleNN, self).__init__()
        if activation_index < 0.33:
            activation = nn.ReLU()
        elif activation_index < 0.66:
            activation = nn.Sigmoid()
        else:
            activation = nn.Tanh()
        self.network = nn.Sequential(
            nn.Linear(input_dim, neuron_size),
            activation,
            nn.Linear(neuron_size, neuron_size),
            activation,
            nn.Linear(neuron_size, 1)
        )

    def forward(self, x):
        return self.network(x)


def train_model(params):
    learning_rate, activation_index, batch_size, neuron_size = params
    x_data = np.linspace(0, np.pi*2, 1000, dtype=np.float32)
    X = torch.tensor(x_data.reshape(-1, 1), dtype=torch.float32)
    y = torch.tensor(np.cos(x_data).reshape(-1, 1), dtype=torch.float32)
    model = SimpleNN(1, neuron_size, activation_index)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    best_mse = np.inf
    best_weights = copy.deepcopy(model.state_dict())
    for epoch in range(2000):
        model.train()
        permutation = torch.randperm(X.size()[0])
        for i in range(0, X.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X[indices], y[indices]
            optimizer.zero_grad()
            output = model(batch_x)
            loss = loss_fn(output, batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mse = loss_fn(model(X), y)
            if mse < best_mse:
                best_mse = mse
                best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return model


def plot_model(model):
    x_plot = np.linspace(0, np.pi*2, 1000, dtype=np.float32)
    X_plot = torch.tensor(x_plot.reshape(-1, 1), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        predictions = model(X_plot).numpy()
    plt.figure(figsize=(14, 7))
    plt.plot(x_plot, np.cos(x_plot), label='True Data (cos)', color='green')
    plt.plot(x_plot, predictions, label='Predicted Outputs',
             color='red', linestyle='--')
    plt.plot(x_plot, np.sin(x_plot), label='Input Data (sin)',
             color='blue', linestyle=':')
    plt.title('Simple MLP Neural Network Predictions')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.show()


def main():
    params = [0.001, 0.5, 50, 10]
    model = train_model(params)
    plot_model(model)


if __name__ == "__main__":
    main()
