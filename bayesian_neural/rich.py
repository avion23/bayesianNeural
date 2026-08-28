"""Deterministic Rich-BLL projection of empirical NTK features."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import BayesianReturnModel


@dataclass(frozen=True, slots=True)
class RichDiagnostics:
    anchors: int
    chronological_anchors: int
    candidate_pool: int
    encoder_parameters: int
    projection_rank: int
    projection_residual_ratio: float
    explained_ntk_fraction: float
    correction_min_eigenvalue: float
    correction_mean_eigenvalue: float
    correction_max_eigenvalue: float
    clipped_eigenvalues: int
    metric_condition_number: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "anchors": self.anchors,
            "chronological_anchors": self.chronological_anchors,
            "candidate_pool": self.candidate_pool,
            "encoder_parameters": self.encoder_parameters,
            "projection_rank": self.projection_rank,
            "projection_residual_ratio": self.projection_residual_ratio,
            "explained_ntk_fraction": self.explained_ntk_fraction,
            "correction_min_eigenvalue": self.correction_min_eigenvalue,
            "correction_mean_eigenvalue": self.correction_mean_eigenvalue,
            "correction_max_eigenvalue": self.correction_max_eigenvalue,
            "clipped_eigenvalues": self.clipped_eigenvalues,
            "metric_condition_number": self.metric_condition_number,
        }


def deterministic_anchor_indices(count: int, requested: int) -> torch.Tensor:
    """Evenly cover chronological regimes without randomized subsampling."""
    if count <= 0 or requested <= 0:
        raise ValueError("count and requested must be positive")
    selected = min(count, requested)
    if selected == count:
        return torch.arange(count, dtype=torch.long)
    indices = torch.linspace(0, count - 1, selected).round().long().unique()
    if len(indices) != selected:
        raise RuntimeError("deterministic anchor construction lost unique indices")
    return indices


@torch.no_grad()
def _diverse_anchor_indices(
    model: BayesianReturnModel,
    normalized_inputs: torch.Tensor,
    *,
    requested: int,
    pool_multiplier: int,
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    """Select a deterministic chronological-plus-k-center anchor cover.

    Pure chronological selection can miss short geometric regimes; pure
    k-center selection can discard long stretches of market history. Reserve a
    deterministic chronological backbone (including both endpoints), then fill
    the remaining budget by farthest-point selection in standard-BLL feature
    space. Cost remains bounded by the candidate pool.
    """
    if requested <= 0 or pool_multiplier <= 0:
        raise ValueError("requested and pool_multiplier must be positive")
    count = len(normalized_inputs)
    pool_size = min(count, max(requested, requested * pool_multiplier))
    candidates = deterministic_anchor_indices(count, pool_size)
    raw_design, _, _, _ = model.raw_design_and_noise(
        normalized_inputs[candidates].to(device)
    )
    points = raw_design[:, :-1].detach().cpu().double()
    if requested >= pool_size:
        return candidates, pool_size, pool_size

    chronological_count = min(
        requested,
        1 if requested == 1 else max(2, requested // 3),
    )
    chronological = deterministic_anchor_indices(
        pool_size, chronological_count
    )
    chosen = chronological.tolist()
    selected_points = points[chronological]
    minimum_distance = torch.cdist(
        points, selected_points, p=2.0
    ).square().min(dim=1).values
    minimum_distance[chronological] = -1.0
    while len(chosen) < requested:
        next_index = int(torch.argmax(minimum_distance))
        chosen.append(next_index)
        distance = (points - points[next_index]).square().sum(dim=1)
        minimum_distance = torch.minimum(minimum_distance, distance)
        minimum_distance[torch.tensor(chosen, dtype=torch.long)] = -1.0
    selected = candidates[torch.tensor(chosen, dtype=torch.long)]
    return torch.sort(selected).values, pool_size, chronological_count


def fit_rich_transform(
    model: BayesianReturnModel,
    normalized_inputs: torch.Tensor,
    *,
    anchors: int,
    anchor_pool_multiplier: int,
    ridge: float,
    strength: float,
    jitter: float,
    max_condition_number: float,
) -> RichDiagnostics:
    """Fit the Rich-BLL eNTK correction without posterior sampling.

    ``H`` contains standard last-layer features and ``J`` contains gradients of
    the trained mean map with respect to all encoder parameters. ``H^T J`` is
    accumulated online, so the full anchor-by-parameter Jacobian is never kept.
    The ridge
    projection ``A = (H^T H + lambda I)^-1 H^T J`` gives the correction
    ``A A^T``. The stored lower Cholesky factor ``L`` satisfies
    ``L L^T = I + strength A A^T``. Consequently, transformed features ``H L``
    define a kernel no smaller than the ordinary BLL kernel.
    """
    if normalized_inputs.dim() != 3 or len(normalized_inputs) == 0:
        raise ValueError("normalized_inputs must be a non-empty 3D tensor")
    if (
        ridge <= 0.0
        or jitter <= 0.0
        or strength < 0.0
        or max_condition_number <= 1.0
    ):
        raise ValueError("ridge/jitter must be positive and strength non-negative")
    if not bool(model.static_fitted):
        raise RuntimeError("condition the static posterior before Rich-BLL fitting")

    dimension = model.posterior_dimension
    device = next(model.parameters()).device
    indices, candidate_pool, chronological_anchors = _diverse_anchor_indices(
        model,
        normalized_inputs,
        requested=min(anchors, len(normalized_inputs)),
        pool_multiplier=anchor_pool_multiplier,
        device=device,
    )
    if len(indices) < dimension:
        raise ValueError(
            f"Rich-BLL needs at least {dimension} anchors for a {dimension}-D head"
        )

    encoder_parameters = tuple(
        parameter for parameter in model.encoder_parameters() if parameter.requires_grad
    )
    parameter_count = sum(parameter.numel() for parameter in encoder_parameters)
    if parameter_count == 0:
        raise ValueError("encoder has no trainable parameters")

    was_training = model.training
    model.eval()
    designs: list[torch.Tensor] = []
    static_mean = model.static_mean.detach().to(device)
    cross = torch.zeros(
        (dimension, parameter_count), dtype=torch.float64
    )
    jacobian_square = 0.0
    try:
        for index in indices.tolist():
            item = normalized_inputs[index : index + 1].to(device)
            raw_design, _, _, _ = model.raw_design_and_noise(item)
            design = raw_design.squeeze(0).detach().cpu().double()
            designs.append(design)
            output = (raw_design.double() @ static_mean).reshape(())
            gradients = torch.autograd.grad(
                output,
                encoder_parameters,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
            jacobian = (
                torch.cat([value.reshape(-1) for value in gradients])
                .detach()
                .cpu()
                .double()
            )
            cross.add_(torch.outer(design, jacobian))
            jacobian_square += float(jacobian.square().sum())
    finally:
        model.train(was_training)

    feature_matrix = torch.stack(designs)
    identity = torch.eye(dimension, dtype=torch.float64)
    gram = feature_matrix.T @ feature_matrix
    ridge_scale = max(float(torch.trace(gram)) / dimension, 1.0)
    regularized = gram + ridge * ridge_scale * identity
    cholesky = torch.linalg.cholesky(regularized)
    # A = (H^T H + lambda I)^-1 H^T J.  Accumulating H^T J avoids
    # retaining the full K-by-P anchor Jacobian while producing the identical
    # projected eNTK correction.
    projected_jacobian = torch.cholesky_solve(cross, cholesky)

    correction = projected_jacobian @ projected_jacobian.T
    correction = 0.5 * (correction + correction.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(correction)
    eigenvalues = eigenvalues.clamp_min(0.0)
    if strength > 0.0:
        maximum_correction = (max_condition_number - 1.0) / strength
        clipped_eigenvalues = int(torch.sum(eigenvalues > maximum_correction))
        eigenvalues = eigenvalues.clamp_max(maximum_correction)
    else:
        clipped_eigenvalues = 0
    correction = eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.T
    metric = identity + strength * correction
    transform = torch.linalg.cholesky(metric + jitter * identity)

    # ||J - H A||_F^2 from additive cross-statistics; no K-by-P matrix.
    cross_term = float((projected_jacobian * cross).sum())
    fitted_square = float(
        (projected_jacobian * (gram @ projected_jacobian)).sum()
    )
    residual_square = max(
        0.0, jacobian_square - 2.0 * cross_term + fitted_square
    )
    residual_ratio = (
        (residual_square / jacobian_square) ** 0.5
        if jacobian_square > 0.0
        else 0.0
    )
    explained = (
        max(0.0, min(1.0, 1.0 - residual_square / jacobian_square))
        if jacobian_square > 0.0
        else 1.0
    )
    singular_values = torch.linalg.svdvals(feature_matrix)
    threshold = singular_values.max() * max(feature_matrix.shape) * torch.finfo(
        singular_values.dtype
    ).eps
    rank = int(torch.sum(singular_values > threshold))
    metric_eigenvalues = torch.linalg.eigvalsh(metric)

    model.set_rich_transform(transform)
    return RichDiagnostics(
        anchors=len(indices),
        chronological_anchors=chronological_anchors,
        candidate_pool=candidate_pool,
        encoder_parameters=parameter_count,
        projection_rank=rank,
        projection_residual_ratio=residual_ratio,
        explained_ntk_fraction=explained,
        correction_min_eigenvalue=float(eigenvalues.min()),
        correction_mean_eigenvalue=float(eigenvalues.mean()),
        correction_max_eigenvalue=float(eigenvalues.max()),
        clipped_eigenvalues=clipped_eigenvalues,
        metric_condition_number=float(
            metric_eigenvalues.max() / metric_eigenvalues.min()
        ),
    )
