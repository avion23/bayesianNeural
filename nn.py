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
        
        self.layers = PyroModule[nn.ModuleList]([])  # Initialize with empty list
        for i in range(len(dims)-1):
            layer = PyroModule[nn.Linear](dims[i], dims[i+1])
            w_scale = (1.0 / np.sqrt(dims[i])) if i < len(dims)-1 else 0.1
            b_scale = 0.1 if i < len(dims)-1 else 0.1
            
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
        sigma = pyro.sample("sigma", dist.Gamma(2.0, 0.5))  # More informative prior
        
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, sigma), obs=y)
        return mean

def train_model(X, Y, params, test_size=0.2):
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=test_size)
    
    learning_rate, _, _, hidden_dim, _ = params
    model = BayesianNN(X.shape[1], int(hidden_dim))
    guide = pyro.infer.autoguide.AutoDiagonalNormal(model)  # Changed from AutoDelta
    optimizer = pyro.optim.Adam({"lr": learning_rate})
    svi = pyro.infer.SVI(model, guide, optimizer, loss=pyro.infer.Trace_ELBO())

    pyro.clear_param_store()
    batch_size = 32
    best_loss = float('inf')
    patience = 7
    no_improve = 0
    
    for epoch in range(30):
        perm = torch.randperm(len(X_train))
        total_loss = 0
        
        for i in range(0, len(X_train), batch_size):
            batch_idx = perm[i:i+batch_size]
            loss = svi.step(X_train[batch_idx], Y_train[batch_idx])
            total_loss += loss
            
        val_loss = svi.evaluate_loss(X_val, Y_val)
        
        if val_loss < best_loss:  # Simplified early stopping condition
            best_loss = val_loss
            no_improve = 0
        else:
            no_improve += 1
            
        if no_improve > patience:
            print(f"Early stopping at epoch {epoch}")
            break
            
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: Loss = {total_loss/len(X_train):.4f}, Val = {val_loss:.4f}")
            
    return model, guide