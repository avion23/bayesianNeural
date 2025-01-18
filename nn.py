import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist 
from pyro.nn import PyroModule, PyroSample

class BayesianNN(PyroModule):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc1 = PyroModule[nn.Linear](input_dim, hidden_dim)
        self.fc2 = PyroModule[nn.Linear](hidden_dim, 1)
        
        # Tighter priors given normalized data
        self.fc1.weight = PyroSample(dist.Normal(0., 0.05).expand([hidden_dim, input_dim]).to_event(2))
        self.fc1.bias = PyroSample(dist.Normal(0., 0.05).expand([hidden_dim]).to_event(1))
        self.fc2.weight = PyroSample(dist.Normal(0., 0.05).expand([1, hidden_dim]).to_event(2))
        self.fc2.bias = PyroSample(dist.Normal(0., 0.05).expand([1]).to_event(1))

    def forward(self, x, y=None):
        x = torch.tanh(self.fc1(x))
        mean = self.fc2(x).squeeze()
        
        # Scale noise based on data std
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, 0.05), obs=y)
        return mean