import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.cma_optimize import _evaluation_loaders
from src.batch_loader import TensorBatchLoader


def _flatten(loader):
    batches = list(loader)
    return tuple(torch.cat(parts) for parts in zip(*batches))


def test_evaluation_loader_preserves_validation_order_and_values():
    x = torch.arange(70, dtype=torch.float32).reshape(14, 5)
    y = torch.linspace(-1.0, 1.0, 14)
    _, loader = _evaluation_loaders((x, y), (x, y), batch_size=4)

    actual_x, actual_y = _flatten(loader)

    assert torch.equal(actual_x, x)
    assert torch.equal(actual_y, y)
    assert len(loader.dataset) == len(x)
    assert len(loader) == 4


def test_evaluation_training_loader_shuffles_deterministically_without_loss():
    x = torch.arange(96, dtype=torch.float32).reshape(24, 4)
    y = torch.arange(24, dtype=torch.float32)

    torch.manual_seed(177)
    train_a, _ = _evaluation_loaders((x, y), (x, y), batch_size=5)
    actual_x_a, actual_y_a = _flatten(train_a)
    torch.manual_seed(177)
    train_b, _ = _evaluation_loaders((x, y), (x, y), batch_size=5)
    actual_x_b, actual_y_b = _flatten(train_b)

    assert torch.equal(actual_y_a, actual_y_b)
    assert torch.equal(actual_x_a, actual_x_b)
    assert torch.equal(actual_y_a.sort().values, y)
    assert torch.equal(actual_x_a, x[actual_y_a.long()])
    assert not torch.equal(actual_y_a, y)


def test_evaluation_training_loader_preserves_dataloader_seeded_order_and_rng():
    x = torch.arange(96, dtype=torch.float32).reshape(24, 4)
    y = torch.arange(24, dtype=torch.float32)
    reference = DataLoader(
        TensorDataset(x, y), batch_size=5, shuffle=True, num_workers=0
    )

    torch.manual_seed(941)
    reference_x, reference_y = _flatten(reference)
    reference_rng = torch.random.get_rng_state()
    torch.manual_seed(941)
    optimized, _ = _evaluation_loaders((x, y), (x, y), batch_size=5)
    optimized_x, optimized_y = _flatten(optimized)
    optimized_rng = torch.random.get_rng_state()

    assert torch.equal(optimized_x, reference_x)
    assert torch.equal(optimized_y, reference_y)
    assert torch.equal(optimized_rng, reference_rng)


def test_evaluation_full_batch_preserves_dataloader_seeded_order_and_rng():
    x = torch.arange(36, dtype=torch.float32).reshape(9, 4)
    y = torch.arange(9, dtype=torch.float32)
    reference = DataLoader(
        TensorDataset(x, y), batch_size=len(x), shuffle=True, num_workers=0
    )

    torch.manual_seed(1257)
    reference_x, reference_y = _flatten(reference)
    reference_rng = torch.random.get_rng_state()
    torch.manual_seed(1257)
    optimized, _ = _evaluation_loaders((x, y), (x, y), batch_size=len(x))
    optimized_x, optimized_y = _flatten(optimized)
    optimized_rng = torch.random.get_rng_state()

    assert torch.equal(optimized_x, reference_x)
    assert torch.equal(optimized_y, reference_y)
    assert torch.equal(optimized_rng, reference_rng)


def test_tensor_batch_loader_eliminates_per_sample_fetches():
    class CountingDataset(TensorDataset):
        def __init__(self, *tensors):
            super().__init__(*tensors)
            self.fetches = 0

        def __getitem__(self, index):
            self.fetches += 1
            return super().__getitem__(index)

    x = torch.arange(32_000, dtype=torch.float32).reshape(2_000, 16)
    y = torch.arange(2_000, dtype=torch.float32)
    reference_dataset = CountingDataset(x, y)
    reference = DataLoader(
        reference_dataset, batch_size=256, shuffle=False, num_workers=0
    )
    optimized = TensorBatchLoader(x, y, batch_size=256, shuffle=False)

    assert sum(batch_x.shape[0] for batch_x, _ in reference) == len(x)
    assert sum(batch_x.shape[0] for batch_x, _ in optimized) == len(x)
    assert reference_dataset.fetches == len(x)
    assert optimized.tensors[0].data_ptr() == x.data_ptr()
