import time
import mlx.core as mx


def generate_linear_data(num_features, num_examples):
    w_star = mx.random.normal((num_features,))
    X = mx.random.normal((num_examples, num_features))
    eps = 1e-2 * mx.random.normal((num_examples,))
    y = X @ w_star + eps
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
        return 0.5 * mx.mean(mx.square(X @ w - y))

    grad_fn = mx.grad(loss_fn)

    tic = time.time()
    for _ in range(num_iters):
        grad = grad_fn(w)
        w = w - lr * grad
        mx.eval(w)
    toc = time.time()

    loss = loss_fn(w)
    throughput = num_iters / (toc - tic)

    print(f"Loss {loss.item():.5f}, Throughput {throughput:.5f} (it/s)")
    return w


def debug_data_spaces(X, y, w_star=None):
    print("X Shape:", X.shape)
    print("X Type:", type(X))
    print("y Shape:", y.shape)
    print("y Type:", type(y))
    if w_star is not None:
        print("w_star Shape:", w_star.shape)
        print("w_star Type:", type(w_star))


X_linear, y_linear, w_star_linear = generate_linear_data(100, 1000)
X_time_series, y_time_series = generate_time_series_data(10, 1000)

print("Linear Regression Data Spaces:")
debug_data_spaces(X_linear, y_linear, w_star_linear)

print("\nTime Series Data Spaces:")
debug_data_spaces(X_time_series, y_time_series)

# Adjusted to use time series data
w = train_model(X_time_series, y_time_series, 10)
