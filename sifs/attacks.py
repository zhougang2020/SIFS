"""Projected-gradient adversarial views used by SIFS."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from .dct import dct_2d, idct_2d


Objective = Callable[[Tensor], Tensor]


def _validate_attack_parameters(epsilon: float, step_size: float, steps: int) -> None:
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if steps < 1:
        raise ValueError("steps must be at least one")


def project_image_delta(
    delta: Tensor,
    images: Tensor,
    epsilon: float,
    *,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> Tensor:
    """Project image perturbations onto both valid pixels and an L-infinity ball.

    The returned perturbation satisfies ``|delta| <= epsilon`` and
    ``clip_min <= images + delta <= clip_max`` elementwise (up to floating-point
    representation).
    """
    if delta.shape != images.shape:
        raise ValueError("delta and images must have identical shapes")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if clip_min >= clip_max:
        raise ValueError("clip_min must be smaller than clip_max")
    if not images.dtype.is_floating_point or not delta.dtype.is_floating_point:
        raise TypeError("images and delta must be floating point")
    if (images < clip_min).any() or (images > clip_max).any():
        raise ValueError("images must already lie inside the valid pixel interval")

    return _project_image_delta_unchecked(
        delta, images, epsilon, clip_min=clip_min, clip_max=clip_max
    )


def _project_image_delta_unchecked(
    delta: Tensor,
    images: Tensor,
    epsilon: float,
    *,
    clip_min: float,
    clip_max: float,
) -> Tensor:
    """Projection kernel for already validated attack inputs."""
    projected = delta.clamp(min=-epsilon, max=epsilon)
    lower = clip_min - images
    upper = clip_max - images
    return torch.maximum(torch.minimum(projected, upper), lower)


def project_l2_ball(delta: Tensor, epsilon: float) -> Tensor:
    """Project each sample onto an L2/Frobenius ball of radius ``epsilon``.

    The first dimension is the batch dimension and all remaining dimensions are
    flattened for the norm.  For token embeddings this is exactly a per-sample
    Frobenius projection.
    """
    if delta.ndim < 2:
        raise ValueError("delta must include a batch dimension and feature dimensions")
    if not delta.dtype.is_floating_point:
        raise TypeError("delta must be floating point")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")

    flat = delta.reshape(delta.shape[0], -1)
    norms = torch.linalg.vector_norm(flat, dim=1, keepdim=True)
    tiny = torch.finfo(delta.dtype).tiny
    factors = (epsilon / norms.clamp_min(tiny)).clamp(max=1.0)
    return (flat * factors).reshape_as(delta)


def _as_scalar_objective(value: Tensor) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError("objective must return a torch.Tensor")
    return value if value.ndim == 0 else value.sum()


def _prepare_frequency_mask(mask: Tensor, reference: Tensor) -> Tensor:
    if mask.ndim < 2 or tuple(mask.shape[-2:]) != tuple(reference.shape[-2:]):
        raise ValueError("frequency_mask must end with the image height and width")
    prepared = mask.to(device=reference.device, dtype=reference.dtype)
    # A common group_expand result is (B, H, W); insert its channel axis.
    if (
        reference.ndim >= 4
        and prepared.ndim == reference.ndim - 1
        and prepared.shape[0] == reference.shape[0]
    ):
        prepared = prepared.unsqueeze(-3)
    while prepared.ndim < reference.ndim:
        prepared = prepared.unsqueeze(0)
    try:
        torch.broadcast_shapes(prepared.shape, reference.shape)
    except RuntimeError as error:
        raise ValueError(
            f"frequency_mask shape {tuple(mask.shape)} is not broadcastable to "
            f"images {tuple(reference.shape)}"
        ) from error
    if not torch.isfinite(prepared).all():
        raise ValueError("frequency_mask must contain only finite values")
    if (prepared < 0).any() or (prepared > 1).any():
        raise ValueError("frequency_mask values must lie in [0, 1]")
    return prepared


def _uniform_image_start(
    images: Tensor,
    epsilon: float,
    *,
    clip_min: float,
    clip_max: float,
    generator: torch.Generator | None,
) -> Tensor:
    delta = torch.empty_like(images).uniform_(
        -epsilon, epsilon, generator=generator
    )
    return _project_image_delta_unchecked(
        delta, images, epsilon, clip_min=clip_min, clip_max=clip_max
    )


def frequency_masked_image_pgd(
    images: Tensor,
    frequency_mask: Tensor,
    objective: Objective,
    *,
    epsilon: float,
    step_size: float,
    steps: int,
    random_start: bool = False,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    generator: torch.Generator | None = None,
    return_delta: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Maximize an objective with mask-modulated image-space L-infinity PGD.

    Each step follows the method exactly: pixel perturbation gradient -> DCT ->
    sign -> continuous frequency mask -> IDCT -> strict image-space projection.
    Inputs and perturbations are in the original ``[0, 1]`` pixel domain.

    ``objective`` receives the current adversarial images and may return either
    a scalar or per-sample losses.  The output is detached from its attack graph.
    """
    _validate_attack_parameters(epsilon, step_size, steps)
    if images.ndim < 3:
        raise ValueError("images must have shape (..., C, H, W) or (..., H, W)")
    if not images.dtype.is_floating_point:
        raise TypeError("images must be floating point")
    if clip_min >= clip_max:
        raise ValueError("clip_min must be smaller than clip_max")

    base = images.detach()
    if (base < clip_min).any() or (base > clip_max).any():
        raise ValueError("images must already lie inside the valid pixel interval")
    mask = _prepare_frequency_mask(frequency_mask, base)
    if epsilon == 0:
        adversarial = base.clone()
        result_delta = torch.zeros_like(base)
        return (adversarial, result_delta) if return_delta else adversarial

    if random_start:
        delta = _uniform_image_start(
            base,
            epsilon,
            clip_min=clip_min,
            clip_max=clip_max,
            generator=generator,
        )
        # Keep the seed in the same soft frequency support as the subsequent
        # updates. In particular, an all-zero mask must produce no perturbation.
        delta = project_image_delta(
            idct_2d(mask * dct_2d(delta)),
            base,
            epsilon,
            clip_min=clip_min,
            clip_max=clip_max,
        )
    else:
        delta = torch.zeros_like(base)

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        with torch.enable_grad():
            adversarial = base + delta
            attack_loss = _as_scalar_objective(objective(adversarial))
            gradient = torch.autograd.grad(
                attack_loss, delta, only_inputs=True, allow_unused=False
            )[0]
        frequency_direction = torch.sign(dct_2d(gradient))
        pixel_direction = idct_2d(mask * frequency_direction)
        delta = _project_image_delta_unchecked(
            delta.detach() + step_size * pixel_direction.detach(),
            base,
            epsilon,
            clip_min=clip_min,
            clip_max=clip_max,
        )

    adversarial = (base + delta).detach()
    result_delta = delta.detach()
    return (adversarial, result_delta) if return_delta else adversarial


def image_adversarial_views(
    images: Tensor,
    semantic_mask: Tensor,
    irrelevant_mask: Tensor,
    semantic_objective: Objective,
    irrelevant_objective: Objective,
    *,
    epsilon: float,
    step_size: float,
    steps: int,
    semantic_random_start: bool = False,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Generate semantic and irrelevant-frequency adversarial image views.

    The irrelevant branch always uses a random feasible start.  Its invariance
    objective has exactly zero gradient at a zero perturbation, so this start is
    required for the branch to move.
    """
    semantic = frequency_masked_image_pgd(
        images,
        semantic_mask,
        semantic_objective,
        epsilon=epsilon,
        step_size=step_size,
        steps=steps,
        random_start=semantic_random_start,
        clip_min=clip_min,
        clip_max=clip_max,
        generator=generator,
    )
    irrelevant = frequency_masked_image_pgd(
        images,
        irrelevant_mask,
        irrelevant_objective,
        epsilon=epsilon,
        step_size=step_size,
        steps=steps,
        random_start=True,
        clip_min=clip_min,
        clip_max=clip_max,
        generator=generator,
    )
    assert isinstance(semantic, Tensor) and isinstance(irrelevant, Tensor)
    return semantic, irrelevant


def _random_l2_start(
    reference: Tensor,
    epsilon: float,
    generator: torch.Generator | None,
) -> Tensor:
    noise = torch.randn(
        reference.shape,
        device=reference.device,
        dtype=reference.dtype,
        generator=generator,
    )
    flat = noise.reshape(noise.shape[0], -1)
    norms = torch.linalg.vector_norm(flat, dim=1, keepdim=True)
    direction = flat / norms.clamp_min(torch.finfo(reference.dtype).tiny)
    radius_shape = (reference.shape[0],) + (1,) * (reference.ndim - 1)
    radii = torch.rand(
        radius_shape,
        device=reference.device,
        dtype=reference.dtype,
        generator=generator,
    )
    return direction.reshape_as(reference) * radii * epsilon


def text_l2_pgd(
    embeddings: Tensor,
    objective: Objective,
    *,
    epsilon: float,
    step_size: float,
    steps: int,
    random_start: bool = False,
    generator: torch.Generator | None = None,
    return_delta: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Maximize an objective under a per-sample L2/Frobenius text budget.

    ``embeddings`` may be sentence vectors ``(B, D)`` or token matrices
    ``(B, L, D)``.  Gradients are normalized over every non-batch dimension and
    every iterate is projected back onto the exact feasible ball.
    """
    _validate_attack_parameters(epsilon, step_size, steps)
    if embeddings.ndim < 2:
        raise ValueError("embeddings must have shape (batch, ...features)")
    if not embeddings.dtype.is_floating_point:
        raise TypeError("embeddings must be floating point")

    base = embeddings.detach()
    if epsilon == 0:
        adversarial = base.clone()
        result_delta = torch.zeros_like(base)
        return (adversarial, result_delta) if return_delta else adversarial
    delta = (
        _random_l2_start(base, epsilon, generator)
        if random_start
        else torch.zeros_like(base)
    )

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        with torch.enable_grad():
            attack_loss = _as_scalar_objective(objective(base + delta))
            gradient = torch.autograd.grad(
                attack_loss, delta, only_inputs=True, allow_unused=False
            )[0]
        flat_gradient = gradient.reshape(gradient.shape[0], -1)
        gradient_norm = torch.linalg.vector_norm(
            flat_gradient, dim=1, keepdim=True
        )
        direction = flat_gradient / gradient_norm.clamp_min(
            torch.finfo(gradient.dtype).tiny
        )
        direction = direction.reshape_as(gradient)
        delta = project_l2_ball(
            delta.detach() + step_size * direction.detach(), epsilon
        )

    adversarial = (base + delta).detach()
    result_delta = delta.detach()
    return (adversarial, result_delta) if return_delta else adversarial


__all__ = [
    "frequency_masked_image_pgd",
    "image_adversarial_views",
    "project_image_delta",
    "project_l2_ball",
    "text_l2_pgd",
]
