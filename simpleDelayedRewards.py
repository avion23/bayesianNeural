import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def calculate_returns_based_rewards(prices, gamma=0.999, horizon=1024):
    """
    Calculate discounted rewards based on returns using vectorized operations.
    Gamma of 0.95 means influence halves in ~14 minutes.
    Horizon of 30 captures influences until they decay to ~1/5th.
    """
    n = len(prices)
    rewards = np.zeros(n)
    gammas = gamma ** np.arange(1, horizon + 1)
    returns = np.zeros((n, horizon))
    for h in range(1, horizon):
        returns[:-h, h] = (prices[h:] - prices[h-1:-1]) / prices[h-1:-1]
    rewards = returns @ gammas
    return rewards


def calculate_difference_based_rewards(prices, gamma=0.95):
    """
    Calculate discounted rewards based on price differences - vectorized version.
    """
    n = len(prices)
    returns = np.diff(prices, append=prices[-1])
    discount_matrix = np.zeros((n, n))
    for i in range(n):
        discount_matrix[i, i:] = gamma ** np.arange(n - i)
    rewards = discount_matrix @ returns
    return rewards


def visualize_rewards(prices, rewards1, rewards2, title="Comparison of Reward Calculations"):
    """Plot price and both reward calculations for comparison."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    ax1.plot(prices, 'b-', label='Price', alpha=0.7)
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.set_title('Price Series')
    ax2.plot(rewards1, 'g-', label='Returns Based', alpha=0.6)
    ax2.plot(rewards2, 'r-', label='Difference Based', alpha=0.6)
    ax2.set_ylabel('Reward')
    ax2.legend()
    ax2.set_title('Reward Comparison')
    decay_ax = fig.add_axes([0.15, 0.47, 0.2, 0.1])
    steps = np.arange(30)
    decay = 0.95 ** steps
    decay_ax.plot(steps, decay, 'k--', alpha=0.5)
    decay_ax.set_title('Influence Decay')
    decay_ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def process_csv(filepath, gamma=0.95, horizon=30, max_points=10000):
    """Process a CSV file and calculate/write rewards."""
    df = pd.read_csv(filepath)
    prices = df['midprice'].values
    returns_rewards = calculate_returns_based_rewards(prices, gamma, horizon)
    df['reward'] = returns_rewards
    df.to_csv(filepath, index=True)

    if max_points and len(prices) > max_points:
        indices = np.linspace(0, len(prices)-1, max_points, dtype=int)
        prices = prices[indices]
        returns_rewards = returns_rewards[indices]
        diff_rewards = calculate_difference_based_rewards(prices, gamma)
        print(f"Sampled to {max_points} points for visualization")
    else:
        diff_rewards = calculate_difference_based_rewards(prices, gamma)

    print(f"\nInfluence decay statistics (gamma={gamma}):")
    for t in [1, 5, 10, 14, 20, horizon]:
        influence = gamma**t
        print(f"After {t:2d} minutes: {influence:.3f}")

    visualize_rewards(prices, returns_rewards, diff_rewards,
                      f"Reward Comparison (γ={gamma}, horizon={horizon})")
    return prices, returns_rewards


def test_reward_calculation():
    """Test the reward calculations with a simple price series."""
    test_prices = np.array([100, 101, 102, 103, 104])
    r1 = calculate_returns_based_rewards(test_prices, gamma=0.95, horizon=30)
    r2 = calculate_difference_based_rewards(test_prices, gamma=0.95)
    assert len(r1) == len(
        test_prices), "Reward length should match price length"
    assert len(r2) == len(
        test_prices), "Reward length should match price length"
    assert not np.any(np.isnan(r1)), "Returns-based rewards contain NaN"
    assert not np.any(np.isnan(r2)), "Difference-based rewards contain NaN"
    print("Basic tests passed!")


if __name__ == "__main__":
    import sys
    test_reward_calculation()
    filepath = sys.argv[1] if len(
        sys.argv) > 1 else "../../trading/discountedRewards/data/xbt-test.csv"
    GAMMA = 0.95  # Halves in ~14 minutes
    HORIZON = 30  # Captures up to ~1/5th influence
    prices, returns_rewards = process_csv(filepath, GAMMA, HORIZON)
