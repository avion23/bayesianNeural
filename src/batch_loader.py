"""Lightweight batch loader for resident in-memory tensors.

Replaces DataLoader+TensorDataset to eliminate per-sample __getitem__
Python overhead and torch.stack collate overhead (~42% of training time).
Uses randperm slicing on contiguous tensors — zero per-item Python.

Each tensor is indexed directly (zero-copy view), avoiding the
concatenate->split->squeeze overhead of a naive DataLoader.

Accepts numpy arrays or torch tensors at construction (numpy is converted
to a contiguous torch tensor once). Shuffling happens per-iteration via
torch.randperm so every epoch sees a different order.
"""

from __future__ import annotations

from typing import Iterator, Optional, Tuple, Union

import numpy as np
import torch

_NumpyOrTensor = Union[np.ndarray, torch.Tensor]


def _to_tensor(x: _NumpyOrTensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.contiguous()
    return torch.as_tensor(np.ascontiguousarray(x))


class TensorBatchLoader:
    """Yields tuples of tensor batches via direct indexing.

    Drop-in replacement for DataLoader(num_workers=0) on resident tensors.
    Supports ``len(loader)`` and ``len(loader.dataset)`` for trainer compat.

    Each tensor is indexed directly (zero-copy view) on every iteration;
    shuffling reseeds a fresh ``torch.randperm`` per epoch so training loops
    that re-iterate the loader see a different order each epoch.
    """

    class _DatasetProxy:
        """Trainer accesses ``len(loader.dataset)`` for dataset_size."""

        def __init__(self, n: int):
            self._n = n

        def __len__(self) -> int:
            return self._n

    def __init__(
        self,
        *tensors: _NumpyOrTensor,
        batch_size: int,
        shuffle: bool,
        mode: Optional[str] = None,
        dataloader_rng: bool = False,
    ):
        if len(tensors) == 0:
            raise ValueError("At least one tensor is required")
        conv = [_to_tensor(t) for t in tensors]
        if not all(t.shape[0] == conv[0].shape[0] for t in conv):
            raise ValueError(
                f"All tensors must have same dim-0 size, got {[t.shape[0] for t in conv]}"
            )
        self.tensors = tuple(conv)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.mode = mode
        self.dataloader_rng = dataloader_rng
        self._n = conv[0].shape[0]
        self._device = conv[0].device
        self.dataset = self._DatasetProxy(self._n)

    def __len__(self) -> int:
        return (self._n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        n = self._n
        tensors = self.tensors
        if self.batch_size >= n and not self.shuffle:
            yield tuple(t[:n] for t in tensors)
            return
        if self.shuffle:
            if self.dataloader_rng:
                torch.empty((), dtype=torch.int64).random_()
                seed = int(torch.empty((), dtype=torch.int64).random_().item())
                generator = torch.Generator()
                generator.manual_seed(seed)
                perm = torch.randperm(n, generator=generator).to(self._device)
            else:
                perm = torch.randperm(n, device=self._device)
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                yield tuple(t[idx] for t in tensors)
        else:
            for i in range(0, n, self.batch_size):
                yield tuple(t[i : i + self.batch_size] for t in tensors)


class IndexedWindowBatchLoader:
    """Materialize only the current batch of windows from 2-D feature arrays."""

    _DatasetProxy = TensorBatchLoader._DatasetProxy

    def __init__(self, sources, *, window_size, batch_size, shuffle):
        if not sources:
            raise ValueError("At least one window source is required")
        self.window_size = int(window_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.sources = []
        self._window_views = []
        counts = []
        feature_count = None
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        for features, targets, starts in sources:
            features = _to_tensor(features)
            targets = _to_tensor(targets)
            starts = _to_tensor(np.asarray(starts, dtype=np.int64))
            if features.ndim != 2:
                raise ValueError("features must be two-dimensional")
            if len(features) < self.window_size:
                raise ValueError("features shorter than window_size")
            if feature_count is not None and features.shape[1] != feature_count:
                raise ValueError("all sources must have the same feature count")
            feature_count = features.shape[1]
            if len(starts) and (
                int(starts.min()) < 0
                or int(starts.max()) + self.window_size > len(features)
            ):
                raise ValueError("window start outside feature array")
            self.sources.append((features, targets, starts))
            self._window_views.append(
                features.unfold(0, self.window_size, 1).transpose(1, 2)
            )
            counts.append(len(starts))
        self._ends = np.cumsum(counts, dtype=np.int64)
        self._n = int(self._ends[-1])
        self.dataset = self._DatasetProxy(self._n)
        self.num_features = int(feature_count)

    def __len__(self):
        return (self._n + self.batch_size - 1) // self.batch_size

    def _batch(self, global_indices):
        if len(self.sources) == 1:
            _features, targets, starts = self.sources[0]
            selected_starts = starts[global_indices]
            return (
                self._window_views[0][selected_starts].reshape(len(global_indices), -1),
                targets[selected_starts],
            )
        parts = []
        for source_idx, (_features, targets, starts) in enumerate(self.sources):
            begin = 0 if source_idx == 0 else int(self._ends[source_idx - 1])
            end = int(self._ends[source_idx])
            selected = global_indices[(global_indices >= begin) & (global_indices < end)]
            if not len(selected):
                continue
            local = selected - begin
            x = self._window_views[source_idx][starts[local]].reshape(len(local), -1)
            y = targets[starts[local]]
            positions = torch.nonzero(
                (global_indices >= begin) & (global_indices < end), as_tuple=False
            ).squeeze(1)
            parts.append((positions, x, y))
        if len(parts) == 1:
            return parts[0][1], parts[0][2]
        x = torch.empty((len(global_indices), self.window_size * self.num_features), dtype=parts[0][1].dtype)
        y = torch.empty(len(global_indices), dtype=parts[0][2].dtype)
        for positions, part_x, part_y in parts:
            x[positions], y[positions] = part_x, part_y
        return x, y

    def __iter__(self):
        indices = torch.randperm(self._n) if self.shuffle else torch.arange(self._n)
        for i in range(0, self._n, self.batch_size):
            yield self._batch(indices[i:i + self.batch_size])
