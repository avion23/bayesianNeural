import logging
import torch
import pyro
import cma
from train_csv import load_market_data, fit_regressor, plot_predictions
import numpy as np
import argparse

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
        
        # Load and check data stability
        X_tensor, Y_scaled, _, _, Y_mean, Y_std = load_market_data(csv_file_path, window_size)
        
        if Y_std.item() < 1e-7:
            logging.info(f"Skipping due to near-zero target std: {Y_std.item():.2e}")
            return float('inf')
            
        model, guide, val_indices = fit_regressor(X_tensor, Y_scaled, params)
        
        with torch.no_grad():
            # CRITICAL: Use only validation data for MSE
            X_val = X_tensor[val_indices]
            Y_val = Y_scaled[val_indices]
            
            predictive = pyro.infer.Predictive(model, guide=guide, num_samples=10)
            predictions = predictive(X_val)['obs'].mean(0)

            # Unscale predictions and targets for meaningful MSE
            predictions_unscaled = predictions * Y_std + Y_mean
            targets_unscaled = Y_val * Y_std + Y_mean

            mse = torch.nn.MSELoss()(predictions_unscaled, targets_unscaled)
            
            # Check for numerical instability
            if torch.isnan(mse) or torch.isinf(mse):
                logging.warning(f"Invalid MSE: {mse.item()}")
                return float('inf')
                
            # Return MSE in original scale for interpretability
            return mse.item()
    except Exception as e:
        logging.error(f"Fitness evaluation failed: {e}")
        return float('inf')

def optimize_model(csv_file_path):
    # More conservative initial guess
    initial_guess = [1e-3, 128, 64]  # Lower initial window size
    bounds = [[1e-4, 32, 20], [1e-2, 256, 200]]

    es = cma.CMAEvolutionStrategy(initial_guess, 0.5, {
        'bounds': bounds,
        'popsize': 8,  # Increased for better exploration
        'maxiter': 50,  # Increased iterations
        'CMA_stds': [1e-3, 32, 20],
        'tolfun': 1e-3,  # Convergence criterion
        'verb_disp': 1  # Display progress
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
    X, Y, midprice, reward, Y_mean, Y_std = load_market_data(csv_path, window_size)
    model, guide, _ = fit_regressor(X, Y, best_params)
    plot_predictions(model, guide, X, reward, Y_mean, Y_std, window_size)

if __name__ == "__main__":
    main()