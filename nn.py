import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
import numpy as np
from sklearn.model_selection import train_test_split

class BayesianNN(PyroModule):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        dims = [input_dim, hidden_dim, 
                int(hidden_dim * 0.75),
                int(hidden_dim * 0.5), 1]
        
        self.layers = PyroModule[nn.ModuleList]([])
        for i in range(len(dims)-1):
            layer = PyroModule[nn.Linear](dims[i], dims[i+1])
            w_scale = (1.0 / np.sqrt(dims[i])) if i < len(dims)-1 else 0.1
            b_scale = 0.1
            
            layer.weight = PyroSample(
                dist.Normal(0., w_scale).expand([dims[i+1], dims[i]]).to_event(2)
            )
            layer.bias = PyroSample(
                dist.Normal(0., b_scale).expand([dims[i+1]]).to_event(1)
            )
            self.layers.append(layer)

    def forward(self, x, y=None):
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        mean = self.layers[-1](x).squeeze()
        sigma = pyro.sample("sigma", dist.Gamma(1.0, 1.0))
        
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, sigma), obs=y)
        return mean