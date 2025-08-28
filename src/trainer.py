import torch
import torch.nn.functional as F
import numpy as np
from .models import BNN
from .utils import compute_loss, compute_metrics

def batch_train_step(model, optimizer, x_price, x_volume, target, vol_target=None, dataset_size=1, beta=1.0, scaler=None, vol_weight=0.2, multitask_wrapper=None):
    model.train()
    optimizer.zero_grad()
    outputs = model(x_price, x_volume)

    main_nll, vol_loss, kl_div = compute_loss(outputs, target, vol_target, model.likelihood)

    if multitask_wrapper is not None:
        combined_nll, main_precision, vol_precision = multitask_wrapper(main_nll, vol_loss)
    else:
        combined_nll = main_nll + vol_weight * vol_loss
        main_precision, vol_precision = 1.0, vol_weight

    total_loss = combined_nll + beta * kl_div / dataset_size
    
    if scaler is not None:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    return total_loss.item(), vol_loss.item(), main_precision, vol_precision