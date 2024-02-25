import torch
import numpy as np
import logging
import cma
import matplotlib.pyplot as plt
from train_csv import train_model, load_and_preprocess_data

csv_file_path = '../../trading/discountedRewards/data/xbt-test.csv'

logging.basicConfig(level=logging.INFO, format='%(message)s')

optimization_history = {'fitness': [], 'params': []}
optimization_loss = []
callback_counter = 0

def optimization_callback(es):
    global optimization_history, callback_counter, optimization_loss
    losses = [fitness_function(x, csv_file_path) for x in es.ask()]
    optimization_history['fitness'].append(min(losses))
    optimization_history['params'].append(es.result.xbest)
    optimization_loss.append(min(losses))
    callback_counter += 1


def optimize_model():
    initial_guess = [0.00104856797, 0.222197467, 1181.59513, 19.9234457, 32]
    es = cma.CMAEvolutionStrategy(initial_guess, 0.00234, {
        'bounds': [[0.0001, 0, 10, 5], [0.01, 3, 2000, 50]],
        'verb_disp': 1,
        'verb_log': 0,
        'CMA_stds': [0.00000002, 0.00000002, 0.00000002, 0.0008]
    })
    while not es.stop():
        solutions = es.ask()
        es.tell(solutions, [fitness_function(x, csv_file_path)
                for x in solutions])
        es.disp()
        optimization_callback(es)
    optimized_params = es.result.xbest
    logging.info(f"Optimized Parameters: {optimized_params}")
    return optimized_params


def fitness_function(params, csv_file_path):
    window_size = int(params[-1])  # Ensure window_size is an integer
    X_tensor, Y_tensor, _, _ = load_and_preprocess_data(
        csv_file_path, window_size)
    model = train_model(X_tensor, Y_tensor, params)
    loss_fn = torch.nn.MSELoss()
    model.eval()
    with torch.no_grad():
        # Corrected to remove the extra parameters
        predictions = model(X_tensor)
        mse = loss_fn(predictions, Y_tensor.view(-1, 1))
    return mse.item()

def main():
    optimized_params = optimize_model()
    logging.info(f"Best Parameters: {optimized_params}")

    model_loss = fitness_function(optimized_params, csv_file_path)
    logging.info(f"Model loss with optimized parameters: {model_loss}")
    plt.figure(figsize=(10, 6))
    plt.plot(optimization_loss, label='Model Loss', marker='o')
    plt.xlabel('Run Number')
    plt.ylabel('Model Loss (MSE)')
    plt.title('Optimization Progress: Run Number vs Model Loss')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
