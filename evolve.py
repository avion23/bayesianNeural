import torch
import numpy as np
import logging
import cma
import matplotlib.pyplot as plt
from functools import partial
from train_csv import load_data, train

logging.basicConfig(level=logging.INFO, format='%(message)s')


def optimization_callback(es):
   min_loss = es.result.fbest
   print(f"Params: {es.result.xbest}, Global Min Loss: {min_loss}")
   return {'fitness': min_loss, 'params': es.result.xbest}


def validate_params(params):
    """Validate and convert parameters to appropriate types"""
    try:
        window_size = max(1, min(100, int(params[-1])))  # Clamp between 1-100
        hidden_dim = max(1, min(2000, int(params[3])))   # Clamp between 1-2000
        learning_rate = float(params[0])

        return [learning_rate, params[1], params[2], hidden_dim, window_size]
    except (ValueError, TypeError) as e:
        raise ValueError(f"Parameter validation failed: {e}")


def fitness_function(params, csv_file_path):
    try:
        # Params expected by train_csv.py: [learning_rate, ?, ?, hidden_dim, window_size]
        window_size = max(1, min(100, int(params[4])))
        hidden_dim = max(1, min(2000, int(params[3])))

        X_tensor, Y_tensor, _, _ = load_data(csv_file_path, window_size)
        model, _ = train(X_tensor, Y_tensor, params)

        with torch.no_grad():
            predictions = model(X_tensor).view(-1, 1)
            mse = torch.nn.functional.mse_loss(
                predictions, Y_tensor.view(-1, 1))
        return mse.item()
    except Exception as e:
        print(f"Error in fitness evaluation: {e}")
        return float('inf')


def optimize_model(csv_file_path, fitness_function):
    # [lr, ?, batch_size, hidden_dim, window_size]
    initial_guess = [1e-4, 0.0, 1024, 512, 160]
    bounds = [[1e-5, 0, 64, 256, 80], [1e-3, 3, 2048, 1024, 320]]

    es = cma.CMAEvolutionStrategy(initial_guess, 0.00234, {
        'bounds': bounds,
        'verb_disp': 1,
        'CMA_stds': [1e-6, 1e-6, 1e-6, 1e-6, 1e-6]
    })

    history = []
    while not es.stop():
        solutions = es.ask()
        fitnesses = [fitness_function(x) for x in solutions]
        es.tell(solutions, fitnesses)
        history.append(optimization_callback(es))

    return es.result.xbest, history


def plot_optimization_progress(history):
    plt.figure(figsize=(10, 6))
    plt.plot([h['fitness'] for h in history], marker='o')
    plt.xlabel('Run Number')
    plt.ylabel('Model Loss (MSE)')
    plt.title('Optimization Progress: Run Number vs Model Loss')
    plt.show()


def main(csv_file_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fitness_func(params):
        return fitness_function(params, csv_file_path)

    best_params, history = optimize_model(csv_file_path, fitness_func)
    logging.info(f"Best Parameters: {best_params}")
    logging.info(
        f"Model loss with optimized parameters: {fitness_func(best_params)}")
    plot_optimization_progress(history)

if __name__ == "__main__":
    main('../../trading/discountedRewards/data/xbt-test.csv')
