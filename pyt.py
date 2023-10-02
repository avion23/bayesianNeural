import logging
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO)

class ProbabilisticNN:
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
        class ProbabilisticBNN(nn.Module):
            def __init__(self, input_dim):
                super(ProbabilisticBNN, self).__init__()
                self.fc1 = nn.Linear(input_dim, 100)
                self.fc2 = nn.Linear(100, 100)
                self.fc3 = nn.Linear(100, 2)

            def forward(self, x):
                x = F.batch_norm(x, torch.zeros(input_dim), torch.ones(input_dim), training=True)
                x = torch.sigmoid(self.fc1(x))
                x = torch.sigmoid(self.fc2(x))
                x = self.fc3(x)
                return x

        input_dim = self.window
        return ProbabilisticBNN(input_dim)

    def train(self):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        for epoch in range(self.epochs):
            for batch_x, batch_y in self.train_loader:
                optimizer.zero_grad()
                output = self.model(batch_x)
                batch_y_expanded = torch.cat([batch_y.unsqueeze(-1), batch_y.unsqueeze(-1)], dim=1)
                loss = criterion(output, batch_y_expanded)
                loss.backward()
                optimizer.step()

    def plot(self):
        self.model.eval()
        means = []
        stddevs = []
        with torch.no_grad():
            for batch_x, _ in self.test_loader:
                output = self.model(batch_x)
                means.extend(output[:, 0].numpy())
                stddevs.extend(torch.exp(output[:, 1]).numpy())
                
        prediction_mean = np.array(means).flatten()
        prediction_stddev = np.array(stddevs).flatten()
        upper_bound = prediction_mean + prediction_stddev
        lower_bound = prediction_mean - prediction_stddev
        
        x_plot = np.linspace(0, 10, len(prediction_mean)).astype(np.float32)
        x_data = np.linspace(0, 10, self.n_samples).astype(np.float32)
        y_data = np.sin(x_data).astype(np.float32)
        y_output = np.cos(x_data).astype(np.float32)
        
        plt.figure(figsize=(14, 7))
        
        plt.plot(x_data[self.window:], y_data[self.window:], label='Input Data (sin)', color='green')
        plt.plot(x_data[self.window:], y_output[self.window:], label='True Output Data (cos)', color='blue')
        
        plt.scatter(x_plot, prediction_mean, label='Predicted Means', color='red')
        plt.fill_between(x_plot, lower_bound, upper_bound, color='pink', alpha=0.5, label='95% CI')
        
        plt.title('Probabilistic Bayesian Neural Network Predictions')
        plt.xlabel('Time')
        plt.ylabel('Value')
        plt.legend()
        plt.show()


# Usage
nn_model = ProbabilisticNN()
nn_model.train()
nn_model.plot()
