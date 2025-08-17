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
from src import BNN, SinglePassDataset, set_seed
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import smooth_kl_annealing
OUTPUT_DIR = Path("results/evaluations/cma_multitask_results")
BTC_DATA_CSV = "btc_training_fixed.csv"
ETH_DATA_CSV = "ethusdt_training_data_full.csv"
BOUNDS = {
    "gamma": (0.995, 0.999),
    "horizon": (1000, 2000),
    "learning_rate": (0.0005, 0.002),
    "hidden_size": (200, 400),
    "batch_size": (64, 256),
    "vol_weight": (0.1, 0.5)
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
        else:
            val = max(lo, min(hi, val))
        
        result[key] = val
    
    return result
def train_multitask_bnn(gamma, horizon, learning_rate, hidden_size, batch_size, vol_weight,
                       train_data, val_data, epochs=25, window=256, return_correlations=True,
                       use_uncertainty_weighting=True):
    
    try:
        set_seed(42)
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        
        train_dataset = SinglePassDataset(train_data, window_size=window, stride=5,
                                        gamma=gamma, horizon=horizon)
        
        val_preprocessor = train_dataset.preprocessor
        val_dataset = SinglePassDataset(val_data, window_size=window, stride=20,
                                      gamma=gamma, horizon=horizon,
                                      input_stats=train_dataset.input_stats,
                                      target_stats=(train_dataset.target_mean, train_dataset.target_std),
                                      preprocessor=val_preprocessor)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                                 num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                               num_workers=4, pin_memory=True)
        
        
        model = BNN(window_size=window, 
                   feature_sizes=[hidden_size * 2, hidden_size], 
                   bnn_sizes=[hidden_size, 3],
                   use_student_t=True,
                   predict_volatility=True)
        model.to(device)
        
        multitask_wrapper = None
        if use_uncertainty_weighting:
            multitask_wrapper = MultiTaskLossWrapper().to(device)
            all_params = list(model.parameters()) + list(multitask_wrapper.parameters())
        else:
            all_params = model.parameters()
        
        optimizer = torch.optim.Adam(all_params, lr=learning_rate, weight_decay=0.0)
        
        for epoch in range(epochs):
            model.train()
            if multitask_wrapper:
                multitask_wrapper.train()
            
            beta = smooth_kl_annealing(epoch, epochs, max_beta=0.1)
            
            for x_price, x_volume, target, vol_target in train_loader:
                if multitask_wrapper:
                    loss, vol_loss, _, _ = batch_train_step(
                        model, optimizer, x_price, x_volume, target, vol_target,
                        dataset_size=len(train_dataset), beta=beta,
                        use_student_t=True, multitask_wrapper=multitask_wrapper
                    )
                else:
                    loss, vol_loss, _, _ = batch_train_step(
                        model, optimizer, x_price, x_volume, target, vol_target,
                        dataset_size=len(train_dataset), beta=beta,
                        use_student_t=True, vol_weight=vol_weight
                    )
        
        model.eval()
        if multitask_wrapper:
            multitask_wrapper.eval()
        
        main_preds = []
        main_targets = []
        vol_preds = []
        vol_targets = []
        
        with torch.no_grad():
            for x_price, x_volume, target, vol_target in val_loader:
                x_price = x_price.to(device)
                x_volume = x_volume.to(device)
                
                outputs = model(x_price, x_volume)
                pred_mean, pred_log_scale, pred_log_df, vol_pred, kl_div = outputs
                
                main_preds.extend(pred_mean.cpu().numpy())
                main_targets.extend(target.cpu().numpy())
                vol_preds.extend(vol_pred.cpu().numpy())
                vol_targets.extend(vol_target.cpu().numpy())
        
        main_corr = np.corrcoef(main_preds, main_targets)[0, 1] if len(main_preds) > 10 else 0.0
        vol_corr = np.corrcoef(vol_preds, vol_targets)[0, 1] if len(vol_preds) > 10 else 0.0
        
        main_corr = main_corr if not np.isnan(main_corr) else 0.0
        vol_corr = vol_corr if not np.isnan(vol_corr) else 0.0
        
        if return_correlations:
            return main_corr, vol_corr
        else:
            return main_corr
        
    except Exception as e:
        print(f"Training failed: {e}")
        if return_correlations:
            return 0.0, 0.0
        else:
            return 0.0
def evaluate_multitask_params(norm_params, train_data, val_data, fitness_mode='combined'):
    hp = denormalize(norm_params)
    start_time = time.time()
    
    main_corr, vol_corr = train_multitask_bnn(
        gamma=hp['gamma'],
        horizon=hp['horizon'], 
        learning_rate=hp['learning_rate'],
        hidden_size=hp['hidden_size'],
        batch_size=hp['batch_size'],
        vol_weight=hp['vol_weight'],
        train_data=train_data,
        val_data=val_data,
        use_uncertainty_weighting=True
    )
    
    if fitness_mode == 'combined':
        vol_weight = 0.3
        fitness = main_corr + vol_weight * vol_corr
    elif fitness_mode == 'main_only':
        fitness = main_corr
    elif fitness_mode == 'vol_only':
        fitness = vol_corr
    else:
        fitness = main_corr
    
    duration = time.time() - start_time
    
    log_row = {
        "timestamp": datetime.utcnow().isoformat(),
        **hp,
        "main_correlation": main_corr,
        "vol_correlation": vol_corr,
        "fitness": fitness,
        "duration_sec": duration
    }
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    log_path = OUTPUT_DIR / "cma_multitask_log.csv"
    write_header = not log_path.exists()
    
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log_row.keys())
        if write_header:
            w.writeheader()
        w.writerow(log_row)
    
    loss = -fitness
    print(f"=== {hp} → main={main_corr:.4f}, vol={vol_corr:.4f}, fitness={fitness:.4f}, time={duration:.1f}s ===")
    
    return loss
def save_cma_state(es, path):
    temp_path = path.with_suffix('.tmp')
    try:
        es.pickle(temp_path)
        temp_path.replace(path)
    except Exception:
        pass
def main(fitness_mode='combined', max_evals=500, asset='btc'):
    OUTPUT_DIR.mkdir(exist_ok=True)
    cma_state_path = OUTPUT_DIR / "cma_multitask_state.pkl"
    
    print("Loading data for multi-task BNN optimization...")
    data = pd.read_csv(BTC_DATA_CSV)
    data = data.iloc[-150000:].reset_index(drop=True)  
    print(f"Using {len(data)} samples for optimization")
    
    max_horizon = 2500
    split_point = int(len(data) * 0.8)
    gap = max_horizon + 512
    
    if split_point - gap <= 0:
        raise ValueError(f"Dataset too small for split with gap: {len(data)} samples, gap={gap}")
    
    train_data = data.iloc[:split_point - gap]
    val_data = data.iloc[split_point:]
    print(f"Train: {len(train_data)} samples, Val: {len(val_data)} samples, Gap: {gap}")
    
    if cma_state_path.exists():
        print("Resuming from saved CMA-ES state...")
        es = cma.fmin(None, None, None, restarts=0, restart_from=str(cma_state_path))
    else:
        print("Starting new CMA-ES optimization...")
        params = 6 * [0.0]
        sigma = 0.5
        options = {
            'popsize': 12,
            'maxfevals': max_evals,
            'tolfun': 1e-6,
            'bounds': [6 * [-3], 6 * [3]],
            'timeout': 10800
        }
        es = cma.CMAEvolutionStrategy(params, sigma, options)
    
    iteration = 0
    while not es.stop():
        solutions = es.ask()
        fitness_values = []
        
        for solution in solutions:
            try:
                fitness = evaluate_multitask_params(solution, train_data, val_data, fitness_mode)
                fitness_values.append(fitness)
            except Exception as e:
                print(f"Evaluation failed: {e}")
                fitness_values.append(1.0)
        
        es.tell(solutions, fitness_values)
        
        if iteration % 5 == 0:
            save_cma_state(es, cma_state_path)
            print(f"Iteration {iteration}: Best fitness = {-es.result.fbest:.4f}")
        
        iteration += 1
    
    res = es.result
    best_hp = denormalize(res.xbest)
    
    with open(OUTPUT_DIR / "best_multitask_params.json", "w") as f:
        json.dump({
            "hyperparameters": best_hp, 
            "best_fitness": -res.fbest,
            "fitness_mode": fitness_mode
        }, f, indent=2)
    
    print(f"\\nBest multi-task hyperparameters: {best_hp}")
    print(f"Best fitness: {-res.fbest:.4f}")
if __name__ == "__main__":
    import sys
    fitness_mode = sys.argv[1] if len(sys.argv) > 1 else 'combined'
    max_evals = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    
    if fitness_mode not in ['combined', 'main_only', 'vol_only']:
        print("Usage: python cma_optimize_multitask.py [combined|main_only|vol_only] [max_evals]")
        print("  combined: optimize main + 0.3*vol correlation (default)")
        print("  main_only: optimize only main task correlation")
        print("  vol_only: optimize only volatility correlation")
        sys.exit(1)
    
    main(fitness_mode, max_evals)