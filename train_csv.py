import time
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from nn import train_model
from pyro.infer import Predictive


def load_and_preprocess_data(csv_file_path, window_size):
    df = pd.read_csv(csv_file_path)
    midprice = df['midprice'].values
    reward = df['reward'].values

    X = np.array([midprice[i:i+window_size]
                 for i in range(len(midprice)-window_size+1)], dtype=np.float32)
    Y = np.array(reward[window_size-1:], dtype=np.float32)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    Y_tensor = torch.tensor(Y, dtype=torch.float32)

    return X_tensor, Y_tensor, midprice[window_size-1:], reward[window_size-1:]


def plot_model(model, guide, X, midprice, reward, window_size):
    model.eval()
    plot_range = window_size * 10  # Define the range as window_size * 10
    with torch.no_grad():
        predictive = Predictive(
            model, guide=guide, num_samples=100, return_sites=("obs",))
        # Limit predictions to the plot_range
        sampled_preds = predictive(X[:plot_range])['obs']
        pred_mean = sampled_preds.mean(0)
        pred_std = sampled_preds.std(0)

        plt.figure(figsize=(10, 5))
        # Limit the x-axis range to plot_range for all plots
        plt.plot(midprice[:plot_range], 'b-', label='Midprice')
        plt.plot(reward[:plot_range], 'g-', label='True Reward')
        plt.plot(np.arange(plot_range), pred_mean.numpy(),
                 'r-', label='Predicted Reward')
        plt.fill_between(np.arange(plot_range), pred_mean.numpy() - pred_std.numpy(),
                         pred_mean.numpy() + pred_std.numpy(), color='orange', alpha=0.5, label='Uncertainty')

        plt.legend()
        plt.xlabel('Time Step')
        plt.ylabel('Value')
        plt.title('Model Predictions with Uncertainty (First ' +
                  str(plot_range) + ' Points)')
        plt.show()


def main(csv_file_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Assuming window_size is still part of params
    params = [0.01, 'relu', 512, 20, 16]
    window_size = params[-1]  # Extract window_size
    X, Y, midprice, reward = load_and_preprocess_data(
        csv_file_path, window_size)
    start_time = time.time()
    # Make sure train_model function is adjusted accordingly
    model, guide = train_model(X, Y, params)
    model.to(device)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    # Pass window_size to plot_model
    plot_model(model, guide, X, midprice, reward, window_size)


if __name__ == "__main__":
    csv_file_path = '../../trading/discountedRewards/data/xbt-test.csv'
    main(csv_file_path)
