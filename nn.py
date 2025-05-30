import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
from pyro.distributions import Normal

class BayesianRegressor(PyroModule):
    def __init__(self, dims, hidden=256):
        super().__init__()
        prior = Normal(0., 0.02)
        
        # Two hidden layers for more capacity
        self.fc1 = PyroModule[nn.Linear](dims, hidden)
        self.fc1.weight = PyroSample(prior.expand([hidden, dims]).to_event(2))
        self.fc1.bias = PyroSample(prior.expand([hidden]).to_event(1))
        
        self.fc2 = PyroModule[nn.Linear](hidden, hidden)
        self.fc2.weight = PyroSample(prior.expand([hidden, hidden]).to_event(2))
        self.fc2.bias = PyroSample(prior.expand([hidden]).to_event(1))
        
        self.fc3 = PyroModule[nn.Linear](hidden, 2)
        self.fc3.weight = PyroSample(prior.expand([2, hidden]).to_event(2))
        self.fc3.bias = PyroSample(prior.expand([2]).to_event(1))

    def forward(self, x, y=None):
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        params = self.fc3(h)
        
        loc, raw_scale = params.chunk(2, dim=-1)
        scale = F.softplus(raw_scale) + 1e-3
        
        with pyro.plate("data", x.shape[0]):
            obs_dist = Normal(loc.squeeze(-1), scale.squeeze(-1))
            pyro.sample("obs", obs_dist, obs=y)
        
        return obs_dist