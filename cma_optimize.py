#!/usr/bin/env python3

import json
import csv
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import cma
import time
from datetime import datetime
from pathlib import Path
from src import BNN, SinglePassDataset, BNNTrainer, set_seed

OUTPUT_DIR = Path("results/evaluations/cma_es_results")
DATA_CSV = "btc_training_fixed.csv"

BOUNDS = {
    "gamma": (0.99, 0.9999),
    "horizon": (1000, 2500),
    "learning_rate": (1e-4, 5e-3),
    "hidden_size": (128, 512),
    "batch_size": (256, 1024)
}

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def denormalize(norm_params):
    p = sigmoid(norm_params)
    result = {}
    keys = list(BOUNDS.keys())
    
    for i, key in enumerate(keys):
        lo, hi = BOUNDS[key]
        val = lo + p[i] * (hi - lo)
        
        if key in ("horizon", "hidden_size", "batch_size"):
            val = int(round(val))
            if key != "horizon":
                val = max(lo, min(hi, int(round(val / 8) * 8)))
            else:
                val = max(lo, min(hi, val))
        elif key == "gamma":
            val = max(lo, min(hi, val))
        else:
            val = max(lo, min(hi, val))
        
        result[key] = val
    
    return result

def train_bnn(gamma, horizon, learning_rate, hidden_size, batch_size, train_data, val_data, epochs=20, window=1024, return_variance=False, use_student_t=True, use_smooth_kl=True):
    
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    try:
        
        train_dataset = SinglePassDataset(train_data, window, stride=1, gamma=gamma, horizon=horizon)
        target_stats = (train_dataset.target_mean, train_dataset.target_std)
        input_stats = train_dataset.input_stats
        val_dataset = SinglePassDataset(val_data, window, stride=1, gamma=gamma, horizon=horizon,
                                       target_stats=target_stats, input_stats=input_stats)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                                 num_workers=0, pin_memory=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                               num_workers=0, pin_memory=False)
        
        if use_student_t:
            model = BNN(window_size=window, 
                       feature_sizes=[hidden_size * 2, hidden_size], 
                       bnn_sizes=[hidden_size, 3],
                       use_student_t=True)
        else:
            model = BNN(window_size=window, 
                       feature_sizes=[hidden_size * 2, hidden_size], 
                       bnn_sizes=[hidden_size, 2],
                       predict_variance=True)
        model.to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        trainer = BNNTrainer(model, optimizer, scheduler, patience=25, 
                            warmup_epochs=8, beta_schedule='cosine', validation_samples=3,
                            use_amp=False, per_batch_beta=True, use_aleatoric=not use_student_t, 
                            use_student_t=use_student_t, use_smooth_schedule=use_smooth_kl)
        trainer.train(train_loader, val_loader, epochs, None, target_stats)
        
        correlation = trainer.best_correlation if not np.isnan(trainer.best_correlation) else 0.0
        
        if return_variance:
            # Return both correlation and stability metrics
            loss_variance = np.var(trainer.loss_history[-10:]) if len(trainer.loss_history) >= 10 else 1.0
            loss_mean = np.mean(trainer.loss_history[-10:]) if len(trainer.loss_history) >= 10 else 1.0
            cv = np.sqrt(loss_variance) / (loss_mean + 1e-8)
            return correlation, cv
        
        return correlation
        
    except Exception as e:
        print(f"Training failed: {e}")
        return 0.0

def evaluate_params(norm_params, train_data, val_data, fitness_mode='correlation'):
    hp = denormalize(norm_params)
    start_time = time.time()
    
    use_student_t = True
    use_smooth_kl = True
    
    if fitness_mode == 'stability':
        corr, cv = train_bnn(
            gamma=hp['gamma'],
            horizon=hp['horizon'], 
            learning_rate=hp['learning_rate'],
            hidden_size=hp['hidden_size'],
            batch_size=hp['batch_size'],
            train_data=train_data,
            val_data=val_data,
            return_variance=True,
            use_student_t=use_student_t,
            use_smooth_kl=use_smooth_kl
        )
        fitness = corr - 0.1 * max(0, cv - 0.5)
    else:
        corr = train_bnn(
            gamma=hp['gamma'],
            horizon=hp['horizon'], 
            learning_rate=hp['learning_rate'],
            hidden_size=hp['hidden_size'],
            batch_size=hp['batch_size'],
            train_data=train_data,
            val_data=val_data,
            use_student_t=use_student_t,
            use_smooth_kl=use_smooth_kl
        )
        fitness = corr
        cv = 0.0
    
    duration = time.time() - start_time
    
    log_row = {
        "timestamp": datetime.utcnow().isoformat(),
        **hp,
        "val_correlation": corr,
        "fitness": fitness if 'fitness' in locals() else corr,
        "loss_cv": cv if 'cv' in locals() else 0.0,
        "duration_sec": duration
    }
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    log_path = OUTPUT_DIR / "cma_log.csv"
    write_header = not log_path.exists()
    
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log_row.keys())
        if write_header:
            w.writeheader()
        w.writerow(log_row)
    
    loss = -fitness if 'fitness' in locals() else -corr
    if 'cv' in locals() and cv > 0:
        print(f"=== {hp} → corr={corr:.4f}, CV={cv:.3f}, fitness={fitness:.4f}, loss={loss:.4f}, time={duration:.1f}s ===")
    else:
        print(f"=== {hp} → corr={corr:.4f}, loss={loss:.4f}, time={duration:.1f}s ===")
    return loss

def save_cma_state(es, path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = Path(str(path) + ".tmp")
        es.pickle(temp_path)
        temp_path.replace(path)
    except Exception:
        pass

def main(fitness_mode='correlation'):
    OUTPUT_DIR.mkdir(exist_ok=True)
    cma_state_path = OUTPUT_DIR / "cma_state.pkl"
    
    print("Loading data...")
    data = pd.read_csv(DATA_CSV)
    data = data.iloc[-100000:]
    print(f"Using {len(data)} samples for optimization")
    
    max_horizon = 2500
    split_point = int(len(data) * 0.80)
    gap = max_horizon + 1024
    
    if split_point - gap <= 0:
        raise ValueError(f"Dataset too small for split with gap: {len(data)} samples, gap={gap}, split_point={split_point}")
    
    train_data = data.iloc[:split_point - gap]
    val_data = data.iloc[split_point:]
    print(f"Train: {len(train_data)} samples, Val: {len(val_data)} samples, Gap: {gap}")
    
    if cma_state_path.exists():
        try:
            es = cma.CMAEvolutionStrategy(cma_state_path)
        except Exception:
            cma_state_path.unlink()
            es = cma.CMAEvolutionStrategy(np.zeros(len(BOUNDS)), 0.5, {
                "popsize": 8, "maxiter": 15, "verb_disp": 1, "seed": 42, "tolfun": 1e-5
            })
    else:
        es = cma.CMAEvolutionStrategy(np.zeros(len(BOUNDS)), 0.5, {
            "popsize": 8, "maxiter": 15, "verb_disp": 1, "seed": 42, "tolfun": 1e-5
        })
    
    while not es.stop():
        solutions = es.ask()
        losses = [evaluate_params(np.array(s), train_data, val_data, fitness_mode) for s in solutions]
        es.tell(solutions, losses)
        es.disp()
        save_cma_state(es, cma_state_path)
    
    res = es.result
    best_hp = denormalize(res.xbest)
    
    with open(OUTPUT_DIR / "best_params.json", "w") as f:
        json.dump({"hyperparameters": best_hp, "best_correlation": -res.fbest}, f, indent=2)
    
    print(f"Best: {best_hp} → correlation={-res.fbest:.4f}")

if __name__ == "__main__":
    import sys
    fitness_mode = sys.argv[1] if len(sys.argv) > 1 else 'correlation'
    if fitness_mode not in ['correlation', 'stability']:
        print("Usage: python cma_optimize.py [correlation|stability]")
        print("  correlation: optimize for correlation only (default)")
        print("  stability: optimize for correlation with stability penalty")
        sys.exit(1)
    main(fitness_mode)