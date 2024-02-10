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
        super(SimpleNN, self).__init__()
        activations = [nn.ReLU(), nn.Sigmoid(), nn.Tanh()]
        activation = activations[int(activation_index % len(activations))]
        self.network = nn.Sequential(
            nn.Linear(input_dim, neuron_size), activation,
            nn.Linear(neuron_size, neuron_size), activation,
            nn.Linear(neuron_size, 1)
        )

    def forward(self, x):
        return self.network(x)


def train_model(params):
    device = check_mps_availability()
    learning_rate, activation_index, batch_size, neuron_size = params
    batch_size = int(batch_size)
    neuron_size = int(neuron_size)

    # print(
    #     f"LR: {learning_rate}, AI: {activation_index}, BS: {batch_size}, NS: {neuron_size}")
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
            epoch_loss = loss_fn(model(X), y).item()

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model = copy.deepcopy(model.state_dict())
            trials = 0
        else:
            trials += 1
            if trials >= patience:
                # print(f"Early stopping on epoch {epoch+1}")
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
    # Learning rate, activation index, batch size, neuron size
    params = [0.00104856797, 0.222197467, 1181.59513, 19.9234457]
    start_time = time.time()
    model = train_model(params)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    model.to('cpu')
    plot_model(model)

if __name__ == "__main__":
    main()
