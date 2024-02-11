import torch
import numpy as np
import logging
import cma
import matplotlib.pyplot as plt
from nn import train_model

logging.basicConfig(level=logging.INFO, format='%(message)s')

optimization_history = {'fitness': [], 'params': []}
optimization_loss = []
callback_counter = 0

def optimization_callback(es):
    global optimization_history, callback_counter, optimization_loss
    solutions = es.ask()
    losses = [fitness_function(x) for x in solutions]
    optimization_history['fitness'].append(min(losses))
    optimization_history['params'].append(es.result.xbest)
    optimization_loss.append(min(losses))
    callback_counter += 1


def optimize_model():
    global optimization_history, callback_counter, optimization_loss
    initial_guess = [0.00104856797, 0.222197467, 1181.59513, 19.9234457]
    bounds = [[0.0001, 0, 10, 5], [0.01, 3, 2000, 50]]
    cma_stds = [0.00000002, 0.00000002, 0.00000002, 0.0008]
    es = cma.CMAEvolutionStrategy(initial_guess, 0.00234, {
        'bounds': bounds,
        'verb_disp': 1,
        'verb_log': 1,
        'verb_filename': None,
        'CMA_stds': cma_stds
    })
    while not es.stop():
        solutions = es.ask()
        es.tell(solutions, [fitness_function(x) for x in solutions])
        es.disp()
        optimization_callback(es)
    optimized_params = es.result.xbest
    logging.info(f"Optimized Parameters: {optimized_params}")
    return optimized_params


def fitness_function(params):
    window_size = 16
    model = train_model(params)
    x_data = np.linspace(0, np.pi*2, 1000, dtype=np.float32)
    X_windows = np.array([x_data[i:i+window_size]
                         for i in range(len(x_data)-window_size+1)])
    X_windows_tensor = torch.tensor(
        X_windows, dtype=torch.float32).view(-1, window_size)
    y_values = np.cos(X_windows[:, -1])
    y_tensor = torch.tensor(y_values, dtype=torch.float32).view(-1, 1)
    loss_fn = torch.nn.MSELoss()
    model.eval()
    with torch.no_grad():
        predictions = model(X_windows_tensor)
        mse = loss_fn(predictions, y_tensor)
    return mse.item()


def main():
    optimized_params = optimize_model()
    logging.info(f"Best Parameters: {optimized_params}")
    model_loss = fitness_function(optimized_params)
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
