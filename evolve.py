import logging
import torch
import pyro
import cma
from train_csv import fit_regressor, plot_predictions
from data_manager import get_data_manager
import numpy as np
import argparse
from uncertainty import evaluate_with_uncertainty, compute_calibration_error

logging.basicConfig(level=logging.INFO, format='%(message)s')

def validate_params(params, window_bounds=(20, 200), hidden_bounds=(32, 256), lr_bounds=(1e-4, 1e-2)):
    """Validate and constrain parameters to sensible ranges"""
    lr, hidden, window = params
    window = int(max(window_bounds[0], min(window_bounds[1], window)))
    hidden = int(max(hidden_bounds[0], min(hidden_bounds[1], hidden)))
    lr = max(lr_bounds[0], min(lr_bounds[1], lr))
    return [lr, hidden, window]

def fitness_function(params, csv_file_path):
    try:
        params = validate_params(params)
        window_size = int(params[2])
        
        dm = get_data_manager(csv_file_path)
        X_tensor, Y_scaled, Y_mean, Y_std = dm.get_sequences(window_size)
        
        if X_tensor.shape[0] == 0:
            logging.warning(f"No sequences for window={window_size}, skipping")
            return float('inf')
        
        if Y_std < 1e-7:
            return float('inf')
            
        model, guide, val_indices = fit_regressor(X_tensor, Y_scaled, params, plot=False)
        
        with torch.no_grad():
            X_val = X_tensor[val_indices]
            Y_val = Y_scaled[val_indices]
            
            # Better uncertainty evaluation
            results = evaluate_with_uncertainty(model, guide, X_val, n_samples=100)
            
            # Unscale predictions for metrics
            pred_mean_unscaled = results['mean'] * Y_std + Y_mean
            Y_val_unscaled = Y_val * Y_std + Y_mean
            
            # MSE for accuracy
            mse = torch.nn.MSELoss()(pred_mean_unscaled, Y_val_unscaled)
            
            # NLL for uncertainty calibration (use scaled values)
            nll = -torch.distributions.Normal(results['mean'], results['std']).log_prob(Y_val).mean()
            
            # Calibration error
            calibration = compute_calibration_error(results, Y_val)
            
            # Combined fitness
            fitness = mse + 0.5 * nll + 0.2 * calibration
            
            if torch.isnan(fitness) or torch.isinf(fitness):
                return float('inf')
                
            return fitness.item()
    except Exception as e:
        logging.error(f"Fitness evaluation failed: {e}")
        return float('inf')

def optimize_model(csv_file_path):
    # Better starting point based on delayed rewards task
    initial_guess = [2e-3, 256, 128]
    bounds = [[5e-4, 128, 30], [5e-3, 512, 256]]

    es = cma.CMAEvolutionStrategy(initial_guess, 0.3, {
        'bounds': bounds,
        'popsize': 16,  # More population for better search
        'maxiter': 100,
        'CMA_stds': [5e-4, 64, 32],
        'CMA_diagonal': True,  # Faster for this problem
        'seed': 42,
        'verb_disp': 1
    })

    history = []
    best_params = initial_guess
    best_fitness = float('inf')
    no_improve_count = 0
    
    try:
        while not es.stop():
            solutions = es.ask()
            fitnesses = [fitness_function(x, csv_file_path) for x in solutions]
            es.tell(solutions, fitnesses)
            
            current_best = min(fitnesses)
            history.append({'fitness': current_best, 'params': solutions[np.argmin(fitnesses)]})
            
            # Update best parameters if we found better ones
            if current_best < best_fitness:
                best_fitness = current_best
                best_params = solutions[np.argmin(fitnesses)]
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            # Early stopping if no improvement
            if no_improve_count >= 5:
                logging.info("Early stopping - no improvement for 5 generations")
                break
                
            logging.info(f"Generation {len(history)}: Best fitness = {best_fitness:.3e}")
            
    except Exception as e:
        logging.error(f"Optimization failed: {e}")
        
    return validate_params(best_params), history

def main(csv_path=None):
    if csv_path is None:
        parser = argparse.ArgumentParser(description='Optimize BNN hyperparameters')
        parser.add_argument('--csv', default='test_data.csv', help='Path to CSV data file')
        args = parser.parse_args()
        csv_path = args.csv
        
    best_params, history = optimize_model(csv_path)
    logging.info(f"Best parameters found: {best_params}")
    
    window_size = int(best_params[2])
    dm = get_data_manager(csv_path)
    X, Y, Y_mean, Y_std = dm.get_sequences(window_size)
    model, guide, _ = fit_regressor(X, Y, best_params)
    
    # Get raw rewards for plotting
    _, raw_rewards = dm._load_raw()
    plot_predictions(model, guide, X, raw_rewards, Y_mean, Y_std, window_size)

if __name__ == "__main__":
    main()