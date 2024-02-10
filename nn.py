import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy

class SimpleNN(nn.Module):
    def __init__(self, input_dim, neuron_size, activation_index):
        super(SimpleNN, self).__init__()
        activations = [nn.ReLU(), nn.Sigmoid(), nn.Tanh()]
        activation = activations[int(activation_index * len(activations))]
        self.network = nn.Sequential(nn.Linear(input_dim, neuron_size), activation, nn.Linear(
            neuron_size, neuron_size), activation, nn.Linear(neuron_size, 1))

    def forward(self, x):
        return self.network(x)

def train_model(params):
    device = torch.device("cpu")
    learning_rate, activation_index, batch_size, neuron_size = params
    window_size = 16
    x_data = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X = np.array([x_data[i:i+window_size]
                 for i in range(len(x_data)-window_size+1)])
    y = np.cos(X[:, -1])
    X = torch.tensor(X, dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.float32, device=device).view(-1, 1)
    model = SimpleNN(window_size, neuron_size, activation_index).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    best_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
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
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X), y).item()
            if val_loss < best_loss:
                best_loss = val_loss
                best_model_wts = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_model_wts)
    return model

def plot_model(model):
    window_size = 16
    x_plot = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X_plot = np.array([x_plot[i:i+window_size]
                      for i in range(len(x_plot)-window_size+1)])
    X_plot_tensor = torch.tensor(
        X_plot, dtype=torch.float32).view(-1, window_size)
    model.eval()
    with torch.no_grad():
        predictions = model(X_plot_tensor).numpy().flatten()
    plt.figure(figsize=(14, 7))
    plt.plot(x_plot[window_size-1:], np.cos(x_plot)
             [window_size-1:], 'g-', label='True Data (cos)')
    plt.plot(x_plot[window_size-1:], predictions,
             'r--', label='Predicted Outputs')
    plt.plot(x_plot, np.sin(x_plot), 'b:', label='Input Data (sin)')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Simple MLP Neural Network Predictions')
    plt.show()

def main():
    params = [0.001, 0.5, 32, 20]
    start_time = time.time()
    model = train_model(params)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    plot_model(model)

if __name__ == "__main__":
    main()
