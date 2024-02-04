from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import logging
import cma
import matplotlib.pyplot as plt
from nn import plot_best_model, train_model, choose_activation, VariationalLinear, fitness_function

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

    # Update the plot every 10 iterations
    if callback_counter % 10 == 0:
        plot_optimization_progress()
    callback_counter += 1


def optimize_model():
    initial_guess = [4.81737337e+01, 4.97660775e-04,
                     2.74097904e-01, 9.08892300e-01]
    cma_stds = [25, 2.5e-5, 0.1]
    es = cma.CMAEvolutionStrategy(initial_guess, 0.5, {'bounds': [
                                  [10, 1e-9, 0, 0], [50, 1e-2, 1, 1]], 'CMA_stds': cma_stds})
    es.optimize(lambda params: fitness_function(params, train_model),
                iterations=250, callback=optimization_callback)
    return es


def main():
    es = optimize_model()
    optimized_params = es.result.xbest
    best_model, X_test, y_test = train_model(optimized_params)
    if best_model:
        plot_best_model(best_model, X_test, y_test)
        logging.info(f"Best Parameters: {optimized_params}")
    else:
        logging.info("Training was unsuccessful.")


if __name__ == "__main__":
    main()
