"""Lightweight batch loader for resident in-memory tensors.

Replaces DataLoader+TensorDataset to eliminate per-sample __getitem__
Python overhead and torch.stack collate overhead.

Accepts numpy arrays or torch tensors. Shuffling is always done via
numpy before conversion to torch, avoiding torch fancy-indexing
segfaults caused by cma's BLAS conflicting with PyTorch on macOS ARM.
"""

from __future__ import annotations

from typing import Iterator, Sequence, Tuple, Union

import numpy as np
import torch

_NumpyOrTensor = Union[np.ndarray, torch.Tensor]


def _to_numpy(x: _NumpyOrTensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


class TensorBatchLoader:
    """Yields tuples of tensor batches via sequential slicing.

    Drop-in replacement for DataLoader(num_workers=0) on resident tensors.
    Supports ``len(loader)`` and ``len(loader.dataset)`` for trainer compat.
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
    ):
        if len(tensors) == 0:
            raise ValueError("At least one tensor is required")

        # Convert all to numpy first for consistent handling
        arrays = [_to_numpy(t) for t in tensors]

        n = arrays[0].shape[0]
        if not all(a.shape[0] == n for a in arrays):
            raise ValueError(
                f"All tensors must have same dim-0 size, got {[a.shape[0] for a in arrays]}"
            )

        self.batch_size = batch_size
        self._n = n
        self.dataset = self._DatasetProxy(n)

        # Shuffle at numpy level — no torch indexing at all
        if shuffle:
            order = np.random.permutation(n)
            arrays = [a[order] for a in arrays]

        # Convert to torch only after shuffling; use from_numpy for zero-copy
        self._tensors = tuple(
            torch.from_numpy(a.copy()).float() if a.dtype != np.float32
            else torch.from_numpy(a.copy())
            for a in arrays
        )

    def __len__(self) -> int:
        return (self._n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        n = self._n
        bs = self.batch_size
        for i in range(0, n, bs):
            yield tuple(t[i : i + bs] for t in self._tensors)
