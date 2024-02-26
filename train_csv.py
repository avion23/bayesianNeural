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

    midprice_standardized = (midprice - np.mean(midprice)) / np.std(midprice)
    reward_standardized = (reward - np.mean(reward)) / np.std(reward)

    X_normalized = np.array([x - x[0] for x in [midprice_standardized[i:i+window_size]
                            for i in range(len(midprice_standardized) - window_size + 1)]], dtype=np.float32)

    Y_normalized = reward_standardized[window_size-1:]

    X_tensor = torch.tensor(X_normalized, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_normalized, dtype=torch.float32)

    return X_tensor, Y_tensor, midprice_standardized, reward_standardized


def plot_model(model, guide, X, midprice, reward, window_size):
    model.eval()
    plot_range = window_size * 10
    with torch.no_grad():
        predictive = Predictive(
            model, guide=guide, num_samples=100, return_sites=("obs",))
        sampled_preds = predictive(X[:plot_range])['obs']
        pred_mean = sampled_preds.mean(0)
        pred_std = sampled_preds.std(0)

        fig, ax1 = plt.subplots(figsize=(10, 5))
        color = 'tab:blue'
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Midprice', color=color)
        ax1.plot(midprice[:plot_range], color=color, label='Midprice')
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()
        color = 'tab:red'
        ax2.set_ylabel('Reward', color=color)
        ax2.plot(np.arange(plot_range), pred_mean.numpy(),
                 'r-', label='Predicted Reward')
        ax2.fill_between(np.arange(plot_range), pred_mean.numpy() - pred_std.numpy(),
                         pred_mean.numpy() + pred_std.numpy(), color='orange', alpha=0.5, label='Uncertainty')
        ax2.plot(np.arange(plot_range),
                 reward[:plot_range], 'g-', label='True Reward')
        ax2.tick_params(axis='y', labelcolor=color)

        fig.tight_layout()
        plt.title('Model Predictions with Uncertainty (First ' +
                  str(plot_range) + ' Points)')
        fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
        plt.show()


def main(csv_file_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = [0.01, 0, 1024, 20, 16]
    window_size = params[-1]
    X, Y, midprice, reward = load_and_preprocess_data(
        csv_file_path, window_size)
    start_time = time.time()
    model, guide = train_model(X, Y, params)
    model.to(device)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    plot_model(model, guide, X, midprice, reward, window_size)


if __name__ == "__main__":
    csv_file_path = '../../trading/discountedRewards/data/xbt-test.csv'
    main(csv_file_path)
