"""
Simple, clean BNN implementation - no complexity, just what works
Based on benchmark results: Student-t priors + 3-layer MLP + 128 hidden
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro
from pyro.nn import PyroModule, PyroSample
from pyro.distributions import Normal, StudentT

class BayesianRegressor(PyroModule):
    """Simple, proven BNN architecture"""
    def __init__(self, dims, hidden=128):
        super().__init__()
        
        # Student-t priors work better for financial data
        prior = StudentT(df=3.0, loc=0., scale=0.02)
        
        # Simple 3-layer MLP
        self.fc1 = PyroModule[nn.Linear](dims, hidden)
        self.fc1.weight = PyroSample(prior.expand([hidden, dims]).to_event(2))
        self.fc1.bias = PyroSample(prior.expand([hidden]).to_event(1))
        
        self.fc2 = PyroModule[nn.Linear](hidden, hidden // 2)
        self.fc2.weight = PyroSample(prior.expand([hidden // 2, hidden]).to_event(2))
        self.fc2.bias = PyroSample(prior.expand([hidden // 2]).to_event(1))
        
        self.fc_out = PyroModule[nn.Linear](hidden // 2, 2)
        self.fc_out.weight = PyroSample(prior.expand([2, hidden // 2]).to_event(2))
        self.fc_out.bias = PyroSample(prior.expand([2]).to_event(1))
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, y=None):
        h = F.relu(self.fc1(x))
        h = self.dropout(h)
        h = F.relu(self.fc2(h))
        params = self.fc_out(h)
        
        loc, raw_scale = params.chunk(2, dim=-1)
        scale = F.softplus(raw_scale) + 1e-4
        
        with pyro.plate("data", x.shape[0]):
            obs_dist = Normal(loc.squeeze(-1), scale.squeeze(-1))
            pyro.sample("obs", obs_dist, obs=y)
        
        return obs_dist