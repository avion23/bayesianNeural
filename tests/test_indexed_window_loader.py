import numpy as np
import torch

from src.batch_loader import IndexedWindowBatchLoader
from src.data_preparation import create_windows_from_features, window_start_indices


def _flatten(loader):
    batches = list(loader)
    return tuple(torch.cat(parts) for parts in zip(*batches))


def test_indexed_windows_match_materialized_windows_exactly():
    features = np.arange(240, dtype=np.float32).reshape(40, 6)
    targets = np.linspace(-2, 2, 40, dtype=np.float32)
    starts = window_start_indices(features, targets, 7, 3)
    expected_x, expected_y = create_windows_from_features(features, targets, 7, 3)
    loader = IndexedWindowBatchLoader(
        [(features, targets, starts)], window_size=7, batch_size=4, shuffle=False
    )

    actual_x, actual_y = _flatten(loader)

    assert torch.equal(actual_x, torch.from_numpy(expected_x.copy()).reshape(len(starts), -1))
    assert torch.equal(actual_y, torch.from_numpy(expected_y))


def test_indexed_windows_preserve_filtered_start_indices():
    features = np.arange(80, dtype=np.float32).reshape(20, 4)
    targets = np.arange(20, dtype=np.float32)
    mask = np.ones(20, dtype=bool)
    mask[[3, 9]] = False
    starts = window_start_indices(features, targets, 4, 3, mask)
    loader = IndexedWindowBatchLoader(
        [(features, targets, starts)], window_size=4, batch_size=8, shuffle=False
    )

    actual_x, actual_y = _flatten(loader)

    assert torch.equal(actual_y, torch.from_numpy(targets[starts]))
    assert torch.equal(actual_x[:, 0], torch.from_numpy(features[starts, 0]))
    materialized_x, materialized_y = create_windows_from_features(
        features, targets, 4, 3, mask
    )
    assert np.array_equal(materialized_y, targets[starts])
    assert np.array_equal(materialized_x[:, 0, 0], features[starts, 0])


def test_indexed_loader_storage_does_not_scale_by_window_size():
    rows, features_count, window = 10_000, 6, 120
    features = np.zeros((rows, features_count), dtype=np.float32)
    targets = np.zeros(rows, dtype=np.float32)
    starts = window_start_indices(features, targets, window, 8)
    loader = IndexedWindowBatchLoader(
        [(features, targets, starts)], window_size=window, batch_size=256, shuffle=False
    )

    stored_elements = sum(t.numel() for source in loader.sources for t in source)
    eager_window_elements = len(starts) * window * features_count
    assert stored_elements < eager_window_elements / 10
    batch_x, _ = next(iter(loader))
    assert batch_x.shape == (256, window * features_count)
    assert (
        loader._window_views[0].untyped_storage().data_ptr()
        == loader.sources[0][0].untyped_storage().data_ptr()
    )


def test_indexed_loader_multi_source_preserves_global_order():
    a = np.arange(48, dtype=np.float32).reshape(12, 4)
    b = np.arange(100, 180, dtype=np.float32).reshape(20, 4)
    ya, yb = np.arange(12, dtype=np.float32), np.arange(20, dtype=np.float32) + 100
    sa = window_start_indices(a, ya, 3, 2)
    sb = window_start_indices(b, yb, 3, 4)
    loader = IndexedWindowBatchLoader(
        [(a, ya, sa), (b, yb, sb)], window_size=3, batch_size=4, shuffle=False
    )

    _, actual_y = _flatten(loader)

    expected = torch.from_numpy(np.concatenate((ya[sa], yb[sb])))
    assert torch.equal(actual_y, expected)


def test_indexed_loader_multi_source_windows_match_with_shuffled_indices(monkeypatch):
    a = torch.arange(60, dtype=torch.float32).reshape(15, 4).requires_grad_()
    b = torch.arange(80, dtype=torch.float32).reshape(20, 4).requires_grad_()
    sa = np.array([5, 0, 8], dtype=np.int64)
    sb = np.array([10, 2], dtype=np.int64)
    permutation = torch.tensor([4, 0, 3, 1, 2])
    monkeypatch.setattr(torch, "randperm", lambda _n: permutation)
    loader = IndexedWindowBatchLoader(
        [(a, torch.arange(15), sa), (b, torch.arange(20), sb)],
        window_size=3, batch_size=5, shuffle=True,
    )

    actual_x, actual_y = next(iter(loader))
    expected_x = torch.stack([
        b[2:5].flatten(), a[5:8].flatten(), b[10:13].flatten(),
        a[0:3].flatten(), a[8:11].flatten(),
    ])
    assert torch.equal(actual_x, expected_x)
    assert torch.equal(actual_y, torch.tensor([2, 5, 10, 0, 8]))
    actual_x.sum().backward()
    assert a.grad is not None and b.grad is not None


def test_indexed_loader_rejects_invalid_unsorted_starts():
    with np.testing.assert_raises_regex(ValueError, "outside feature array"):
        IndexedWindowBatchLoader(
            [(np.zeros((10, 2), np.float32), np.zeros(10), [8, 0])],
            window_size=3, batch_size=2, shuffle=False,
        )
