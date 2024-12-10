import logging
import torch
import pyro
import cma
from train_csv import load_data, train, plot_model

logging.basicConfig(level=logging.INFO, format='%(message)s')

def optimization_callback(es):
    return {'fitness': es.result.fbest, 'params': es.result.xbest}

def validate_params(params):
    window_size = max(20, min(200, int(params[-1])))
    hidden_dim = max(32, min(256, int(params[3])))
    learning_rate = max(1e-4, min(1e-2, float(params[0])))
    return [learning_rate, params[1], params[2], hidden_dim, window_size]

def fitness_function(params, csv_file_path):
    try:
        params = validate_params(params)
        window_size = int(params[4])
        X_tensor, Y_tensor, _, _ = load_data(csv_file_path, window_size)
        model, guide = train(X_tensor, Y_tensor, params)
        
        with torch.no_grad():
            predictive = pyro.infer.Predictive(model, guide=guide, num_samples=10)
            predictions = predictive(X_tensor)['obs'].mean(0)
            mse = torch.nn.MSELoss()(predictions, Y_tensor)
        return mse.item()
    except Exception as e:
        logging.error(f"Fitness evaluation failed: {e}")
        return float('inf')

def optimize_model(csv_file_path):
    initial_guess = [5e-3, 0.0, 128, 128, 100]
    bounds = [
        [1e-4, 0, 32, 32, 20],
        [1e-2, 1, 256, 256, 200]
    ]

    es = cma.CMAEvolutionStrategy(initial_guess, 0.5, {
        'bounds': bounds,
        'popsize': 4,
        'maxiter': 20,
        'CMA_stds': [1e-3, 0.2, 32, 32, 20]
    })

    history = []
    best_params = initial_guess
    try:
        while not es.stop():
            solutions = es.ask()
            fitnesses = [fitness_function(x, csv_file_path) for x in solutions]
            es.tell(solutions, fitnesses)
            history.append(optimization_callback(es))
            best_params = es.result.xbest

            if len(history) > 5 and abs(history[-1]['fitness'] - history[-5]['fitness']) < 1e-5:
                logging.info("Early stopping - loss converged")
                break
    except Exception as e:
        logging.error(f"Optimization failed: {e}")
        
    return best_params, history

def main(csv_path='../../trading/discountedRewards/data/xbt-test.csv'):
    best_params, history = optimize_model(csv_path)
    window_size = int(best_params[-1])
    X, Y, midprice, reward = load_data(csv_path, window_size)
    model, guide = train(X, Y, best_params)
    plot_model(model, guide, X, midprice, reward)

if __name__ == "__main__":
    main()