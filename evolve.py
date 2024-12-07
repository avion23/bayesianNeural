import logging
import torch
import cma
import matplotlib.pyplot as plt
from train_csv import load_data, train, plot_model

logging.basicConfig(level=logging.INFO, format='%(message)s')

def optimization_callback(es):
    min_loss = es.result.fbest
    print(f"Params: {es.result.xbest}, Min Loss: {min_loss}")
    return {'fitness': min_loss, 'params': es.result.xbest}

def validate_params(params):
    window_size = max(20, min(50, int(params[-1])))  # Keep window size reasonable
    hidden_dim = max(64, min(256, int(params[3])))   # Larger hidden_dim
    learning_rate = max(1e-4, min(1e-2, float(params[0])))
    return [learning_rate, params[1], params[2], hidden_dim, window_size]

def fitness_function(params, csv_file_path, subset_size=100000):
    try:
        params = validate_params(params)
        window_size = int(params[4])

        X_tensor, Y_tensor, _, _ = load_data(csv_file_path, window_size)
        if len(X_tensor) > subset_size:
            idx = torch.randperm(len(X_tensor))[:subset_size]
            X_tensor = X_tensor[idx]
            Y_tensor = Y_tensor[idx]

        model, _ = train(X_tensor, Y_tensor, params)

        with torch.no_grad():
            predictions = model(X_tensor)  # Already gives shape [batch_size, 1]
            mse = torch.nn.MSELoss()(predictions, Y_tensor)
        return mse.item()
    except Exception as e:
        logging.error(f"Fitness evaluation failed: {e}")
        return float('inf')

def optimize_model(csv_file_path):
    initial_guess = [5e-3, 0.0, 128, 128, 30]  # Adjusted initial guess
    bounds = [
        [1e-4, 0, 64, 64, 20],     # lower bounds
        [1e-2, 1, 512, 256, 50]     # upper bounds
    ]

    es = cma.CMAEvolutionStrategy(initial_guess, 0.5, {
        'bounds': bounds,
        'popsize': 8,              # Increased population
        'maxiter': 40,             # Increased max iterations
        'CMA_stds': [1e-3, 0.2, 32, 32, 5]  # Adjusted standard deviations
    })

    history = []
    while not es.stop():
        solutions = es.ask()
        fitnesses = [fitness_function(x, csv_file_path) for x in solutions]
        es.tell(solutions, fitnesses)
        history.append(optimization_callback(es))

        if len(history) > 5 and abs(history[-1]['fitness'] - history[-5]['fitness']) < 1e-5:
            logging.info("Early stopping - loss converged")
            break

    return es.result.xbest, history

def plot_optimization_progress(history):
    plt.figure(figsize=(10, 6))
    plt.plot([h['fitness'] for h in history], marker='o')
    plt.xlabel('Run Number')
    plt.ylabel('Model Loss (MSE)')
    plt.title('Optimization Progress')
    plt.show()

def main(csv_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_params, history = optimize_model(csv_path)
    logging.info(f"Best Parameters: {best_params}")
    plot_optimization_progress(history)

    # Final evaluation on full dataset
    window_size = int(best_params[-1])
    X, Y, midprice, reward = load_data(csv_path, window_size)
    model, guide = train(X, Y, best_params)
    plot_model(model, guide, X, midprice, reward)

if __name__ == "__main__":
    main('../../trading/discountedRewards/data/xbt-test.csv')