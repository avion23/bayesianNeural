import torch
import numpy as np
import logging
import cma
import matplotlib.pyplot as plt
# Ensure these are defined in nn_module.py
from nn import plot_model, train_model

logging.basicConfig(level=logging.INFO)
optimization_history = {'fitness': [], 'params': []}
callback_counter = 0  # Counter for callback calls

def plot_optimization_progress():
    fitness = np.array(optimization_history['fitness'])
    params = np.array(optimization_history['params'])
    if params.shape[1] >= 2:
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        param1 = params[:, 0]
        param2 = params[:, 1]
        ax.plot(param1, param2, fitness,
                label='Fitness Evolution', color='b', marker='o')
        ax.set_xlabel('Param 1')
        ax.set_ylabel('Param 2')
        ax.set_zlabel('Fitness')
        ax.set_title('Fitness Evolution in Parameter Space')
        ax.legend()
        plt.tight_layout()
        plt.pause(0.1)
    else:
        logging.warning("Insufficient parameters for 3D plotting.")

def optimization_callback(es):
    global callback_counter
    optimization_history['fitness'].append(es.result.fbest)
    optimization_history['params'].append(es.result.xbest)
    if callback_counter % 10 == 0:
        plot_optimization_progress()
    callback_counter += 1


def fitness_function(model, X_test, y_test):
    """Evaluate the model's performance on the test set and return the negative MSE as fitness."""
    model.eval()  # Ensure the model is in evaluation mode
    with torch.no_grad():
        predictions = model(X_test)
        mse_loss = torch.nn.functional.mse_loss(predictions, y_test)
    # In a genetic algorithm, we often minimize the fitness, so return negative MSE for maximization
    return -mse_loss.item()

def optimize_model():
    # Adapt these parameters based on your model's expected input
    # Example: [epochs, learning_rate, activation_index, dummy_parameter]
    initial_guess = [50, 0.001, 0.5, 1]
    # Standard deviations for CMA-ES optimization
    cma_stds = [10, 0.0001, 0.1, 0]
    es = cma.CMAEvolutionStrategy(
        initial_guess,
        0.5,  # Initial standard deviation
        {
            # Bounds for each parameter
            'bounds': [[10, 1e-5, 0, 0], [100, 0.01, 1, 1]],
            'CMA_stds': cma_stds
        }
    )
    es.optimize(lambda params: -fitness_function(*train_model(params[0], params[1], params[2], params[3])),
                iterations=250, callback=optimization_callback)
    return es

def main():
    es = optimize_model()
    optimized_params = es.result.xbest
    best_model, X_test, y_test = train_model(*optimized_params)
    if best_model:
        plot_model(best_model, X_test, y_test)
        logging.info(f"Best Parameters: {optimized_params}")
    else:
        logging.info("Training was unsuccessful.")

if __name__ == "__main__":
    main()
