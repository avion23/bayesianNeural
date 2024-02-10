import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy


def check_mps_availability():
    return torch.device("mps")

class SimpleNN(nn.Module):
    def __init__(self, input_dim, neuron_size, activation_index):
        super(SimpleNN, self).__init__()
        activation_functions = [nn.ReLU(), nn.Sigmoid(), nn.Tanh()]
        activation = activation_functions[int(activation_index % 3)]
        self.network = nn.Sequential(
            nn.Linear(input_dim, int(neuron_size)),
            activation,
            nn.Linear(int(neuron_size), int(neuron_size)),
            activation,
            nn.Linear(int(neuron_size), 1)
        )

    def forward(self, x):
        return self.network(x)


def train_model(params, device=None):
    learning_rate, activation_index, batch_size, neuron_size = map(
        float, params)
    batch_size = int(batch_size)
    neuron_size = int(neuron_size)
    x_data = np.linspace(0, np.pi*2, 1000, dtype=np.float32)
    X = torch.tensor(x_data.reshape(-1, 1), dtype=torch.float32, device=device)
    y = torch.tensor(np.cos(x_data).reshape(-1, 1),
                     dtype=torch.float32, device=device)
    model = SimpleNN(1, neuron_size, activation_index)
    if device:
        model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()
    best_mse = np.inf
    best_weights = copy.deepcopy(model.state_dict())
    patience = 20
    wait = 0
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
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
    model.load_state_dict(best_weights)
    if device:
        model.to('cpu')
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
    device = check_mps_availability()
    params = [0.001, 0.5, 1000, 10]
    start_time = time.time()
    model = train_model(params, device)
    end_time = time.time()
    print(f"Training time: {end_time - start_time} seconds")
    if device:
        model.to('cpu')
    plot_model(model)

if __name__ == "__main__":
    main()
