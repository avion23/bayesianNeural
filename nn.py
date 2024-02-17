import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy


class SimpleNN(nn.Module):
    def __init__(self, input_dim, neuron_size, activation='relu'):
        super(SimpleNN, self).__init__()
        activations = {'relu': nn.ReLU(), 'sigmoid': nn.Sigmoid(),
                       'tanh': nn.Tanh()}
        activation = activations.get(activation, nn.ReLU())
        self.network = nn.Sequential(
            nn.Linear(input_dim, neuron_size),
            activation,
            nn.Linear(neuron_size, neuron_size),
            activation,
            nn.Linear(neuron_size, 1)
        )

    def forward(self, x):
        return self.network(x)


def generate_data(window_size, total_points=1000):
    x_data = np.linspace(0, 2 * np.pi, total_points, dtype=np.float32)
    X = np.array([x_data[i:i+window_size]
                 for i in range(len(x_data)-window_size+1)])
    y = np.cos(X[:, -1])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).view(-1, 1)


def train_model(params, device):
    learning_rate, activation, batch_size, neuron_size = params
    window_size = 16
    X, y = generate_data(window_size)
    model = SimpleNN(window_size, int(neuron_size), activation).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    best_loss = float('inf')

    X, y = X.to(device), y.to(device)  # Move data to device a single time

    for epoch in range(2000):
        model.train()
        permutation = torch.randperm(X.size(0))
        for i in range(0, X.size(0), batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X[indices], y[indices]
            optimizer.zero_grad()
            output = model(batch_x)
            loss = loss_fn(output, batch_y)
            loss.backward()
            optimizer.step()

        # Reduce validation frequency to every 10 epochs
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X), y).item()
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_model_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_wts)
    return model


def plot_model(model, device, window_size=16):
    x_plot = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X_plot = np.array([x_plot[i:i+window_size]
                      for i in range(len(x_plot)-window_size+1)])
    X_plot_tensor = torch.tensor(
        X_plot, dtype=torch.float32, device=device).view(-1, window_size)
    model.eval()
    with torch.no_grad():
        predictions = model(X_plot_tensor).cpu().numpy().flatten()
    plt.plot(x_plot[window_size-1:], np.cos(x_plot)
             [window_size-1:], 'g-', label='True Data (cos)')
    plt.plot(x_plot[window_size-1:], predictions,
             'r--', label='Predicted Outputs')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Simple MLP Neural Network Predictions')
    plt.show()


def main():
    device = torch.device("cpu")
    # learning_rate, activation, batch_size, neuron_size
    params = [0.001, 'sigmoid', 32, 20]
    start_time = time.time()
    model = train_model(params, device)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    plot_model(model, device)


if __name__ == "__main__":
    main()
