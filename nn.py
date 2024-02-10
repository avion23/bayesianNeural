import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy

def check_mps_availability():
    return torch.device("cpu") if torch.backends.mps.is_available() else torch.device("cpu")

class SimpleNN(nn.Module):
    def __init__(self, input_dim, neuron_size, activation_index):
        super().__init__()
        activations = [nn.ReLU(), nn.Sigmoid(), nn.Tanh()]
        activation = activations[int(activation_index % len(activations))]
        self.network = nn.Sequential(
            nn.Linear(input_dim, neuron_size), activation,
            nn.Linear(neuron_size, neuron_size), activation,
            nn.Linear(neuron_size, 1)
        )

    def forward(self, x):
        return self.network(x)


def train_model(params, device):
    learning_rate, activation_index, _, neuron_size = params
    x_data = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X, y = torch.tensor(x_data[:, None], device=device), torch.tensor(
        np.cos(x_data)[:, None], device=device)

    model = SimpleNN(1, neuron_size, activation_index).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_loss = float('inf')
    patience, trials = 10, 0

    for epoch in range(2000):
        model.train()
        optimizer.zero_grad()
        output = model(X)
        loss = loss_fn(output, y)
        loss.backward()
        optimizer.step()

        epoch_loss = loss.item()

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model = copy.deepcopy(model.state_dict())
            trials = 0
        else:
            trials += 1
            if trials >= patience:
                print(f"Early stopping on epoch {epoch+1}")
                break

    model.load_state_dict(best_model)
    return model

def plot_model(model):
    x_plot = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X_plot = torch.tensor(x_plot[:, None], dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        predictions = model(X_plot).numpy()
    plt.figure(figsize=(14, 7))
    plt.plot(x_plot, np.cos(x_plot), label='True Data (cos)', color='green')
    plt.plot(x_plot, predictions, label='Predicted Outputs',
             linestyle='--', color='red')
    plt.legend()
    plt.show()

def main():
    device = check_mps_availability()
    # Learning rate, activation index, batch size, neuron size
    params = [0.001, 1, 1000, 20]
    start_time = time.time()
    model = train_model(params, device)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    if device:
        model.to('cpu')
    plot_model(model)

if __name__ == "__main__":
    main()
