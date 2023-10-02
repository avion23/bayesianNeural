import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)

n_samples = 1000
x_data = np.linspace(0, 10, n_samples).astype(np.float32)
y_data = np.sin(x_data).astype(np.float32)
y_output = np.cos(x_data).astype(np.float32)

window = 250
X = [y_data[i: i + window] for i in range(len(y_data) - window)]
y = y_output[window:]
X = np.array(X)
y = np.array(y)

train_size = int(0.8 * len(X))

X_train, X_test = torch.tensor(X[:train_size]), torch.tensor(X[train_size:])
y_train, y_test = torch.tensor(y[:train_size]), torch.tensor(y[train_size:])

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

class NegativeLogLikelihood(nn.Module):
    def __init__(self):
        super(NegativeLogLikelihood, self).__init__()

    def forward(self, output, target):
        mean = output[:, 0]
        std_dev = torch.exp(output[:, 1])
        normal_dist = torch.distributions.Normal(mean, std_dev)
        return -torch.mean(normal_dist.log_prob(target))

        
class ProbabilisticBNN(nn.Module):
    def __init__(self):
        super(ProbabilisticBNN, self).__init__()
        self.fc1 = nn.Linear(window, 100)
        self.fc2 = nn.Linear(100, 100)
        self.fc3 = nn.Linear(100, 2)
        self.running_mean = torch.zeros(window)
        self.running_var = torch.ones(window)

    def forward(self, x):
        x = F.batch_norm(x, self.running_mean, self.running_var, training=True)
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        x = self.fc3(x)
        return x

model = ProbabilisticBNN()

criterion = NegativeLogLikelihood()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(500):
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()

# Test the model and collect predictions
predictions = []
with torch.no_grad():
    for batch_x, _ in test_loader:
        output = model(batch_x)
        predictions.extend(output.numpy())

predictions = np.array(predictions)

        
# Test model and collect predictions
model.eval()
means = []
stddevs = []

with torch.no_grad():
    for batch_x, _ in test_loader:
        output = model(batch_x)
        means.extend(output[:, 0].numpy())
        stddevs.extend(torch.exp(output[:, 1]).numpy())

# Reshape prediction arrays
prediction_mean = np.array(means).flatten()
prediction_stddev = np.array(stddevs).flatten()

# Confidence intervals
upper_bound = prediction_mean + prediction_stddev
lower_bound = prediction_mean - prediction_stddev

# Plotting
plt.figure(figsize=(14, 7))
plt.plot(x_data[window:], y_data[window:], label='Input Data (sin)', color='green')
plt.plot(x_data[window:], y_output[window:], label='True Output Data (cos)', color='blue')

# Check for length match
if len(x_data[train_size + window:]) == len(prediction_mean):
    plt.scatter(x_data[train_size + window:], prediction_mean, label='Predicted Means', color='red')
else:
    print("x and y lengths do not match. Skipping scatter plot.")

plt.fill_between(x_data[train_size + window:], lower_bound, upper_bound, color='pink', alpha=0.5, label='95% CI')
plt.title('Probabilistic Bayesian Neural Network Predictions')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.show()

