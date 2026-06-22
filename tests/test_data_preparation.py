import numpy as np

from src.data_preparation import create_multibranch_windows, create_windows_from_features


def test_create_windows_targets_start_index():
    features = np.arange(30, dtype=np.float32).reshape(15, 2)
    targets = np.arange(15, dtype=np.float32) + 100

    win_x, win_y = create_windows_from_features(
        features, targets, window_size=3, stride=2
    )

    assert np.array_equal(win_x[0], features[0:3])
    assert np.array_equal(win_x[1], features[2:5])
    assert win_y.tolist()[:3] == [100.0, 102.0, 104.0]


def test_create_windows_keeps_last_causal_window():
    features = np.arange(10, dtype=np.float32).reshape(5, 2)
    targets = np.arange(3, dtype=np.float32)

    win_x, win_y = create_windows_from_features(
        features, targets, window_size=3, stride=1
    )

    assert win_x.shape == (3, 3, 2)
    assert win_y.tolist() == [0.0, 1.0, 2.0]
    assert np.array_equal(win_x[-1], features[2:5])


def test_create_windows_requires_enough_features():
    features = np.arange(4, dtype=np.float32).reshape(2, 2)
    targets = np.arange(2, dtype=np.float32)

    win_x, win_y = create_windows_from_features(
        features, targets, window_size=3, stride=1
    )

    assert win_x.shape == (0, 3, 2)
    assert win_y.shape == (0,)


def test_multibranch_targets_start_index():
    features = np.random.default_rng(42).normal(size=(220, 18)).astype(np.float32)
    targets = np.arange(220, dtype=np.float32) + 1000

    w1m, w15m, w1h, win_y = create_multibranch_windows(
        features, targets, stride=46
    )

    assert w1m.shape[0] == win_y.shape[0]
    assert w15m.shape[0] == win_y.shape[0]
    assert w1h.shape[0] == win_y.shape[0]
    assert win_y[0] == targets[46]
