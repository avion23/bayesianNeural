import time
import mlx.core as mx
import numpy as np
import matplotlib.pyplot as plt

def generate_linear_data(num_features, num_examples):
    w_star = mx.random.normal((num_features,))
    X = mx.random.normal((num_examples, num_features))
    eps = 1e-2 * mx.random.normal((num_examples,))
    y = mx.matmul(X, w_star) + eps
    return X, y, w_star

def generate_time_series_data(window_size, total_points=1000):
    x_data = mx.linspace(0, 2 * mx.pi, total_points)
    windows = [x_data[i:i+window_size]
               for i in range(total_points - window_size + 1)]
    X = mx.stack(windows, axis=0)
    y = mx.cos(X[:, -1])
    return X, y

def train_model(X, y, num_features, num_iters=10_000, lr=0.01):
    w = 1e-2 * mx.random.normal((num_features,))
    def loss_fn(w):
        return 0.5 * mx.mean(mx.square(mx.matmul(X, w) - y))
    grad_fn = mx.grad(loss_fn)
    tic = time.time()
    for _ in range(num_iters):
        grad = grad_fn(w)
        w -= lr * grad
        mx.eval(w)
    toc = time.time()
    loss = loss_fn(w)
    throughput = num_iters / (toc - tic)
    print(f"Loss {loss.item():.5f}, Throughput {throughput:.5f} (it/s)")
    return w


def plot_predictions(w, window_size=16):
    x_plot = np.linspace(0, 2 * np.pi, 1000, dtype=np.float32)
    X_plot = np.array([x_plot[i:i+window_size]
                      for i in range(len(x_plot) - window_size + 1)])
    w_np = np.array(w.tolist())
    predictions = np.dot(X_plot, w_np)
    plt.plot(x_plot[window_size-1:], np.cos(x_plot)
             [window_size-1:], 'g-', label='True Data (cos)')
    plt.plot(x_plot[window_size-1:], predictions,
             'r--', label='Predicted Outputs')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Linear Regression Predictions')
    plt.show()

X_linear, y_linear, w_star_linear = generate_linear_data(100, 1000)
X_time_series, y_time_series = generate_time_series_data(10, 1000)

w = train_model(X_time_series, y_time_series, 10)

plot_predictions(w, 10)
