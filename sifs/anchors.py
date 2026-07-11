"""Construction and use of reliability-aware semantic anchor codes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor


@dataclass(frozen=True)
class AnchorBank:
    """Text-derived semantic references used during SIFS training.

    Attributes:
        codes: Binary anchor codes with values in ``{-1, +1}``, shape ``(N, K)``.
        reliability: Relative bit confidence in ``[0, 1]``, shape ``(N, K)``.
        evidence: Pre-binarization anchor evidence, shape ``(N, K)``.
    """

    codes: Tensor
    reliability: Tensor
    evidence: Tensor

    def __len__(self) -> int:
        return self.codes.shape[0]

    def __iter__(self) -> Iterator[Tensor]:
        """Allow ``codes, reliability, evidence = bank`` unpacking."""
        yield self.codes
        yield self.reliability
        yield self.evidence

    def to(self, *args: object, **kwargs: object) -> "AnchorBank":
        """Return a bank with all tensors converted via :meth:`torch.Tensor.to`."""
        return AnchorBank(
            codes=self.codes.to(*args, **kwargs),
            reliability=self.reliability.to(*args, **kwargs),
            evidence=self.evidence.to(*args, **kwargs),
        )


def binary_sign(x: Tensor) -> Tensor:
    """Binarize a tensor to ``{-1, +1}``, with ``sign(0) = +1``."""
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def _validate_matrix(name: str, value: Tensor) -> None:
    if value.ndim != 2:
        raise ValueError(f"{name} must be a matrix, got shape {tuple(value.shape)}")


def _stable_float_dtype(*values: Tensor) -> torch.dtype:
    dtype = values[0].dtype
    for value in values[1:]:
        dtype = torch.promote_types(dtype, value.dtype)
    if not dtype.is_floating_point:
        raise TypeError("Anchor operations require floating-point tensors")
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def semantic_relationship(labels: Tensor, other_labels: Tensor | None = None) -> Tensor:
    """Return the multi-label relevance matrix ``I(labels @ other_labels.T > 0)``."""
    _validate_matrix("labels", labels)
    other = labels if other_labels is None else other_labels
    _validate_matrix("other_labels", other)
    if labels.shape[1] != other.shape[1]:
        raise ValueError("Label matrices must have the same category dimension")
    other = other.to(device=labels.device)
    return (labels.to(dtype=torch.float32) @ other.to(dtype=torch.float32).T) > 0


@torch.no_grad()
def build_anchor_bank(
    text_hashes: Tensor,
    labels: Tensor,
    *,
    block_size: int = 512,
    eps: float = 1.0e-8,
) -> AnchorBank:
    """Construct all text-derived anchors using bounded row blocks.

    The implementation follows the paper exactly.  For query ``i`` it uses
    ``w+ = alpha / |P_i|`` and ``w- = (1 - alpha) / |N_i|``, where ``alpha``
    is label cosine similarity.  Only a ``block_size x N`` relationship matrix
    is materialized, which permits construction on large training sets without
    changing the result.

    Args:
        text_hashes: Frozen continuous textual hashes ``(N, K)``.
        labels: Multi-hot labels ``(N, C)``.
        block_size: Number of query anchors built in one block.
        eps: Stability constant in relative bit reliability.

    Returns:
        An :class:`AnchorBank` containing codes, reliability, and evidence.
    """
    _validate_matrix("text_hashes", text_hashes)
    _validate_matrix("labels", labels)
    if text_hashes.shape[0] != labels.shape[0]:
        raise ValueError("text_hashes and labels must contain the same number of samples")
    if not text_hashes.dtype.is_floating_point:
        raise TypeError("text_hashes must be floating point")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if eps <= 0:
        raise ValueError("eps must be positive")

    count, bits = text_hashes.shape
    if count == 0:
        raise ValueError("Cannot construct an anchor bank from an empty dataset")

    device = text_hashes.device
    dtype = text_hashes.dtype
    work_dtype = _stable_float_dtype(text_hashes)
    hash_values = text_hashes.to(dtype=work_dtype)
    label_values = labels.to(device=device, dtype=work_dtype)
    label_norms = torch.linalg.vector_norm(label_values, dim=1)
    evidence_work = torch.empty((count, bits), device=device, dtype=work_dtype)

    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        query_labels = label_values[start:stop]
        overlap = query_labels @ label_values.T
        positive = overlap > 0
        negative = ~positive

        denominator = label_norms[start:stop, None] * label_norms[None, :]
        alpha = torch.where(
            denominator > 0,
            overlap / denominator.clamp_min(torch.finfo(work_dtype).tiny),
            torch.zeros_like(overlap),
        ).clamp(0.0, 1.0)

        positive_count = positive.sum(dim=1, keepdim=True)
        negative_count = negative.sum(dim=1, keepdim=True)
        positive_weights = (
            alpha
            * positive.to(work_dtype)
            / positive_count.clamp_min(1).to(work_dtype)
        )
        negative_weights = (
            (1.0 - alpha)
            * negative.to(work_dtype)
            / negative_count.clamp_min(1).to(work_dtype)
        )
        evidence_work[start:stop] = (
            positive_weights @ hash_values - negative_weights @ hash_values
        )

    codes = binary_sign(evidence_work).to(dtype=dtype)
    maximum = evidence_work.abs().amax(dim=1, keepdim=True)
    reliability = (evidence_work.abs() / (maximum + eps)).to(dtype=dtype)
    evidence = evidence_work.to(dtype=dtype)
    return AnchorBank(codes=codes, reliability=reliability, evidence=evidence)


def reliability_weighted_similarity(
    representations: Tensor,
    anchors: Tensor,
    reliability: Tensor,
    *,
    eps: float = 1.0e-8,
) -> Tensor:
    """Compute the confidence-aware cosine similarity from the paper.

    Inputs follow normal PyTorch broadcasting rules and must share the same
    final (hash-bit) dimension.
    """
    if representations.shape[-1] != anchors.shape[-1]:
        raise ValueError("Representations and anchors must have equal bit dimensions")
    if reliability.shape[-1] != anchors.shape[-1]:
        raise ValueError("Reliability and anchors must have equal bit dimensions")
    if eps <= 0:
        raise ValueError("eps must be positive")

    work_dtype = _stable_float_dtype(representations, anchors, reliability)
    device = representations.device
    representations = representations.to(dtype=work_dtype)
    anchors = anchors.to(device=device, dtype=work_dtype)
    reliability = reliability.to(device=device, dtype=work_dtype)
    weighted_representation = representations * reliability
    weighted_anchor = anchors * reliability
    numerator = (weighted_representation * weighted_anchor).sum(dim=-1)
    denominator = (
        torch.linalg.vector_norm(weighted_representation, dim=-1)
        * torch.linalg.vector_norm(weighted_anchor, dim=-1)
        + eps
    )
    return numerator / denominator


def reliability_weighted_distance(
    representations: Tensor,
    anchors: Tensor,
    reliability: Tensor,
    *,
    eps: float = 1.0e-8,
) -> Tensor:
    """Return ``1 - reliability_weighted_similarity(...)``."""
    return 1.0 - reliability_weighted_similarity(
        representations, anchors, reliability, eps=eps
    )


def pairwise_reliability_weighted_similarity(
    representations: Tensor,
    anchors: Tensor,
    reliability: Tensor,
    *,
    eps: float = 1.0e-8,
) -> Tensor:
    """Compute all ``B x M`` similarities using each anchor's reliability.

    The algebra avoids creating a ``B x M x K`` tensor.
    """
    _validate_matrix("representations", representations)
    _validate_matrix("anchors", anchors)
    _validate_matrix("reliability", reliability)
    if anchors.shape != reliability.shape:
        raise ValueError("anchors and reliability must have identical shapes")
    if representations.shape[1] != anchors.shape[1]:
        raise ValueError("Representations and anchors must have equal bit dimensions")
    if eps <= 0:
        raise ValueError("eps must be positive")

    work_dtype = _stable_float_dtype(representations, anchors, reliability)
    representations = representations.to(dtype=work_dtype)
    anchors = anchors.to(device=representations.device, dtype=work_dtype)
    reliability = reliability.to(
        device=representations.device, dtype=work_dtype
    )
    squared_reliability = reliability.square()
    numerator = representations @ (anchors * squared_reliability).T
    representation_norm = torch.sqrt(
        representations.square() @ squared_reliability.T
    )
    anchor_norm = torch.sqrt(
        (anchors.square() * squared_reliability).sum(dim=1)
    )
    return numerator / (representation_norm * anchor_norm.unsqueeze(0) + eps)


def hardest_negative_similarity(
    representations: Tensor,
    anchor_codes: Tensor,
    anchor_reliability: Tensor,
    *,
    query_labels: Tensor | None = None,
    anchor_labels: Tensor | None = None,
    negative_mask: Tensor | None = None,
    block_size: int = 1024,
    eps: float = 1.0e-8,
) -> tuple[Tensor, Tensor]:
    """Find the exact hardest negative while scanning candidate blocks.

    Negatives can be specified either by ``query_labels`` and ``anchor_labels``
    (no full relationship matrix is allocated), or by a Boolean
    ``negative_mask`` of shape ``(B, N)``.  The returned indices refer to rows
    of ``anchor_codes``.  Ties are resolved in favor of the lowest index.
    """
    _validate_matrix("representations", representations)
    _validate_matrix("anchor_codes", anchor_codes)
    _validate_matrix("anchor_reliability", anchor_reliability)
    if anchor_codes.shape != anchor_reliability.shape:
        raise ValueError("anchor_codes and anchor_reliability must have identical shapes")
    if representations.shape[1] != anchor_codes.shape[1]:
        raise ValueError("Representations and anchors must have equal bit dimensions")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    batch_size = representations.shape[0]
    candidate_count = anchor_codes.shape[0]
    if candidate_count == 0:
        raise ValueError("At least one candidate anchor is required")

    using_mask = negative_mask is not None
    using_labels = query_labels is not None or anchor_labels is not None
    if using_mask == using_labels:
        raise ValueError(
            "Specify exactly one of negative_mask or query_labels/anchor_labels"
        )
    if negative_mask is not None:
        if negative_mask.shape != (batch_size, candidate_count):
            raise ValueError("negative_mask must have shape (batch_size, candidate_count)")
        negative_mask = negative_mask.to(device=representations.device, dtype=torch.bool)
    else:
        if query_labels is None or anchor_labels is None:
            raise ValueError("Both query_labels and anchor_labels are required")
        _validate_matrix("query_labels", query_labels)
        _validate_matrix("anchor_labels", anchor_labels)
        if query_labels.shape[0] != batch_size:
            raise ValueError("query_labels must have one row per representation")
        if anchor_labels.shape[0] != candidate_count:
            raise ValueError("anchor_labels must have one row per candidate anchor")
        if query_labels.shape[1] != anchor_labels.shape[1]:
            raise ValueError("Query and anchor labels must share a category dimension")
        query_labels = query_labels.to(
            device=representations.device, dtype=representations.dtype
        )
        anchor_labels = anchor_labels.to(
            device=representations.device, dtype=representations.dtype
        )

    # Candidate selection is discrete.  Keeping a graph for every candidate
    # block would defeat chunking at large N, so select exactly under no_grad
    # and then recompute only the chosen similarities below.
    with torch.no_grad():
        selection_dtype = (
            torch.float32
            if representations.dtype in (torch.float16, torch.bfloat16)
            else representations.dtype
        )
        selection_values = torch.full(
            (batch_size,),
            -torch.inf,
            device=representations.device,
            dtype=selection_dtype,
        )
        hardest_indices = torch.full(
            (batch_size,), -1, device=representations.device, dtype=torch.long
        )

        for start in range(0, candidate_count, block_size):
            stop = min(start + block_size, candidate_count)
            similarities = pairwise_reliability_weighted_similarity(
                representations,
                anchor_codes[start:stop],
                anchor_reliability[start:stop],
                eps=eps,
            )
            if negative_mask is not None:
                block_negative = negative_mask[:, start:stop]
            else:
                assert query_labels is not None and anchor_labels is not None
                block_negative = (query_labels @ anchor_labels[start:stop].T) <= 0
            similarities = similarities.masked_fill(~block_negative, -torch.inf)
            block_values, block_offsets = similarities.max(dim=1)
            block_indices = block_offsets + start
            update = block_values > selection_values
            selection_values = torch.where(update, block_values, selection_values)
            hardest_indices = torch.where(update, block_indices, hardest_indices)

    missing = hardest_indices < 0
    if missing.any():
        rows = missing.nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(f"Queries have no negative candidate anchors: rows {rows}")

    selected_codes = anchor_codes.to(device=representations.device)[hardest_indices]
    selected_reliability = anchor_reliability.to(device=representations.device)[
        hardest_indices
    ]
    hardest_values = reliability_weighted_similarity(
        representations, selected_codes, selected_reliability, eps=eps
    )
    return hardest_values, hardest_indices


def anchor_discrimination_margin(
    representations: Tensor,
    positive_codes: Tensor,
    positive_reliability: Tensor,
    anchor_codes: Tensor,
    anchor_reliability: Tensor,
    *,
    query_labels: Tensor | None = None,
    anchor_labels: Tensor | None = None,
    negative_mask: Tensor | None = None,
    block_size: int = 1024,
    eps: float = 1.0e-8,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute positive similarity minus the exact hardest-negative similarity."""
    positive = reliability_weighted_similarity(
        representations, positive_codes, positive_reliability, eps=eps
    )
    negative, indices = hardest_negative_similarity(
        representations,
        anchor_codes,
        anchor_reliability,
        query_labels=query_labels,
        anchor_labels=anchor_labels,
        negative_mask=negative_mask,
        block_size=block_size,
        eps=eps,
    )
    margin = positive - negative
    return (margin, indices) if return_indices else margin


# Short aliases are convenient in objective definitions.
weighted_similarity = reliability_weighted_similarity
weighted_distance = reliability_weighted_distance


__all__ = [
    "AnchorBank",
    "anchor_discrimination_margin",
    "binary_sign",
    "build_anchor_bank",
    "hardest_negative_similarity",
    "pairwise_reliability_weighted_similarity",
    "reliability_weighted_distance",
    "reliability_weighted_similarity",
    "semantic_relationship",
    "weighted_distance",
    "weighted_similarity",
]
