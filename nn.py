import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
from pyro.distributions import Normal

class BayesianRegressor(PyroModule):
    def __init__(self, dims, hidden=128):
        super().__init__()
        weight_scale = 0.02
        prior = Normal(0., weight_scale)
        
        self.proj = PyroModule[nn.Linear](dims, hidden)
        self.proj.weight = PyroSample(prior.expand([hidden, dims]).to_event(2))
        self.proj.bias = PyroSample(prior.expand([hidden]).to_event(1))
        
        self.head = PyroModule[nn.Linear](hidden, 2)
        self.head.weight = PyroSample(prior.expand([2, hidden]).to_event(2))
        self.head.bias = PyroSample(prior.expand([2]).to_event(1))

    def forward(self, x, y=None):
        hidden = torch.relu(self.proj(x))
        params = self.head(hidden)
        loc, scale = params.chunk(2, dim=-1)
        scale = torch.nn.functional.softplus(scale) + 1e-6
        
        with pyro.plate("data", x.shape[0]):
            dist = Normal(loc.squeeze(-1), scale.squeeze(-1))
            if y is None:
                pyro.sample("obs", dist)
            else:
                pyro.sample("obs", dist, obs=y)
            return dist