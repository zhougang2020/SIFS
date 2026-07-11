"""Radial DCT grouping, contribution aggregation, and soft frequency gates."""

from __future__ import annotations

import torch
from torch import Tensor


def radial_frequency_groups(
    height: int,
    width: int,
    num_groups: int,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """Assign DCT locations to equal-cardinality radial bands.

    Coefficients are sorted by the normalized radius
    ``sqrt((u / H)^2 + (v / W)^2)`` and split into consecutive groups.  Every
    coefficient belongs to exactly one group, group identifiers increase from
    low to high frequency, and group sizes differ by at most one.

    Returns:
        A ``(height, width)`` integer map with values in
        ``[0, num_groups - 1]``.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    coefficient_count = height * width
    if not 1 <= num_groups <= coefficient_count:
        raise ValueError(
            "num_groups must be between 1 and the number of coefficients"
        )

    target_device = torch.device("cpu") if device is None else torch.device(device)
    vertical = torch.arange(height, device=target_device, dtype=torch.float64) / height
    horizontal = torch.arange(width, device=target_device, dtype=torch.float64) / width
    radius = torch.sqrt(vertical[:, None].square() + horizontal[None, :].square())
    order = torch.argsort(radius.reshape(-1), stable=True)

    group_by_rank = torch.div(
        torch.arange(coefficient_count, device=target_device) * num_groups,
        coefficient_count,
        rounding_mode="floor",
    )
    flat_groups = torch.empty(
        coefficient_count, device=target_device, dtype=torch.long
    )
    flat_groups[order] = group_by_rank
    return flat_groups.reshape(height, width)


def _validate_group_map(group_map: Tensor, num_groups: int | None = None) -> int:
    if group_map.ndim != 2:
        raise ValueError("group_map must have shape (height, width)")
    if group_map.numel() == 0:
        raise ValueError("group_map cannot be empty")
    if group_map.dtype == torch.bool or group_map.dtype.is_floating_point:
        raise TypeError("group_map must use an integer dtype")
    minimum = int(group_map.min().item())
    maximum = int(group_map.max().item())
    if minimum < 0:
        raise ValueError("group identifiers must be non-negative")
    inferred = maximum + 1
    if num_groups is None:
        num_groups = inferred
    if num_groups <= maximum:
        raise ValueError("num_groups is smaller than an identifier in group_map")
    return num_groups


def frequency_group_counts(
    group_map: Tensor, num_groups: int | None = None
) -> Tensor:
    """Count the DCT coefficients assigned to every group."""
    num_groups = _validate_group_map(group_map, num_groups)
    return torch.bincount(group_map.reshape(-1).long(), minlength=num_groups)


def group_reduce(
    values: Tensor,
    group_map: Tensor,
    *,
    num_groups: int | None = None,
    reduction: str = "sum",
) -> Tensor:
    """Reduce the final two dimensions according to a frequency group map.

    Args:
        values: Tensor with shape ``(..., H, W)``.
        group_map: Integer group identifiers with shape ``(H, W)``.
        num_groups: Output group count.  Inferred from ``group_map`` by default.
        reduction: Either ``"sum"`` or ``"mean"``.

    Returns:
        A tensor with shape ``(..., num_groups)``.
    """
    if values.ndim < 2:
        raise ValueError("values must have at least two dimensions")
    if tuple(values.shape[-2:]) != tuple(group_map.shape):
        raise ValueError("The spatial shape of values must match group_map")
    if not (values.dtype.is_floating_point or values.dtype.is_complex):
        raise TypeError("values must be floating point or complex")
    if reduction not in {"sum", "mean"}:
        raise ValueError("reduction must be 'sum' or 'mean'")

    num_groups = _validate_group_map(group_map, num_groups)
    spatial_size = group_map.numel()
    flat_values = values.reshape(-1, spatial_size)
    flat_groups = group_map.to(device=values.device, dtype=torch.long).reshape(-1)
    output = torch.zeros(
        (flat_values.shape[0], num_groups),
        device=values.device,
        dtype=values.dtype,
    )
    output.scatter_add_(1, flat_groups.expand(flat_values.shape[0], -1), flat_values)
    if reduction == "mean":
        counts = torch.bincount(flat_groups, minlength=num_groups)
        if (counts == 0).any():
            raise ValueError("Mean reduction is undefined for empty frequency groups")
        output = output / counts.to(dtype=values.dtype).unsqueeze(0)
    return output.reshape(*values.shape[:-2], num_groups)


def group_expand(group_values: Tensor, group_map: Tensor) -> Tensor:
    """Broadcast group-level values back to their DCT coefficient locations.

    ``group_values`` has shape ``(..., G)`` and the result has shape
    ``(..., H, W)``.
    """
    if group_values.ndim < 1:
        raise ValueError("group_values must have at least one dimension")
    required_groups = _validate_group_map(group_map)
    if group_values.shape[-1] < required_groups:
        raise ValueError("group_values does not contain every group in group_map")
    indices = group_map.to(
        device=group_values.device, dtype=torch.long
    ).reshape(-1)
    expanded = group_values[..., indices]
    return expanded.reshape(*group_values.shape[:-1], *group_map.shape)


def first_order_frequency_contribution(
    frequencies: Tensor,
    margin_gradient: Tensor,
    group_map: Tensor,
    *,
    channel_dim: int | None = -3,
) -> Tensor:
    """Compute ``sum_{(u,v) in g} F[u,v] * dM/dF[u,v]`` for each group.

    For color images, ``channel_dim`` is summed before group aggregation.  Set
    it to ``None`` to retain all leading dimensions.
    """
    if frequencies.shape != margin_gradient.shape:
        raise ValueError("frequencies and margin_gradient must have identical shapes")
    if frequencies.ndim < 2:
        raise ValueError("Frequency tensors must have at least two dimensions")
    contribution = frequencies * margin_gradient
    if channel_dim is not None:
        if frequencies.ndim < 3:
            raise ValueError("channel_dim cannot be used with a two-dimensional tensor")
        normalized_channel_dim = channel_dim % contribution.ndim
        if normalized_channel_dim >= contribution.ndim - 2:
            raise ValueError("channel_dim must identify a leading, non-spatial dimension")
        contribution = contribution.sum(dim=normalized_channel_dim)
    return group_reduce(contribution, group_map, reduction="sum")


def stable_frequency_scores(
    contributions: Tensor,
    *,
    view_dim: int = 0,
    eta: float = 1.0e-6,
) -> Tensor:
    """Return augmentation-stable scores ``mean(c) / (std(c) + eta)``.

    Population standard deviation is used so a single augmentation view has
    zero variation instead of producing ``NaN``.
    """
    if contributions.ndim == 0:
        raise ValueError("contributions must have at least one dimension")
    if eta <= 0:
        raise ValueError("eta must be positive")
    view_dim %= contributions.ndim
    mean = contributions.mean(dim=view_dim)
    standard_deviation = contributions.std(dim=view_dim, correction=0)
    return mean / (standard_deviation + eta)


def soft_frequency_gates(
    scores: Tensor,
    *,
    margin: float,
    temperature: float,
) -> tuple[Tensor, Tensor]:
    """Map signed stable scores to semantic and irrelevant soft gates."""
    if margin < 0:
        raise ValueError("margin must be non-negative")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    semantic = torch.sigmoid((scores - margin) / temperature)
    irrelevant = torch.sigmoid((-margin - scores) / temperature)
    return semantic, irrelevant


__all__ = [
    "first_order_frequency_contribution",
    "frequency_group_counts",
    "group_expand",
    "group_reduce",
    "radial_frequency_groups",
    "soft_frequency_gates",
    "stable_frequency_scores",
]
