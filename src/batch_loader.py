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
                # Match DataLoader(RandomSampler) so replacing its collation
                # path does not change seeded training order or later RNG use.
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
