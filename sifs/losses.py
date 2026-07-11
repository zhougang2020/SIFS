"""Training objectives used by SIFS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor
from torch.nn import functional as F

from .anchors import reliability_weighted_distance


def pairwise_logistic_hash_loss(image_hash: Tensor, text_hash: Tensor, labels: Tensor) -> Tensor:
    """DCMH-style clean cross-modal likelihood used as the reference ``L_ori``.

    Custom model integrations can replace this function with the pretrained
    method's original clean objective without changing the other SIFS terms.
    """
    if image_hash.shape != text_hash.shape:
        raise ValueError("image_hash and text_hash must have identical shapes")
    if labels.ndim != 2 or labels.shape[0] != image_hash.shape[0]:
        raise ValueError("labels must have shape [batch, classes]")
    similarity = (labels @ labels.t() > 0).to(image_hash.dtype)
    logits = 0.5 * image_hash @ text_hash.t()
    return (F.softplus(logits) - similarity * logits).mean()


def representation_distillation_loss(
    image_hash: Tensor,
    text_hash: Tensor,
    teacher_image_hash: Tensor,
    teacher_text_hash: Tensor,
) -> Tensor:
    bit = image_hash.shape[1]
    image_error = (image_hash - teacher_image_hash.detach()).square().sum(dim=1)
    text_error = (text_hash - teacher_text_hash.detach()).square().sum(dim=1)
    return (image_error + text_error).mean() / bit


def quantization_loss(image_hash: Tensor, text_hash: Tensor) -> Tensor:
    bit = image_hash.shape[1]
    image_error = (image_hash.abs() - 1.0).square().sum(dim=1)
    text_error = (text_hash.abs() - 1.0).square().sum(dim=1)
    return (image_error + text_error).mean() / bit


def anchor_robustness_loss(
    clean_image_hash: Tensor,
    clean_text_hash: Tensor,
    semantic_image_hash: Tensor,
    adversarial_text_hash: Tensor,
    anchors: Tensor,
    reliability: Tensor,
    lambda_adversarial: float,
) -> Tensor:
    clean = (
        reliability_weighted_distance(clean_image_hash, anchors, reliability).mean()
        + reliability_weighted_distance(clean_text_hash, anchors, reliability).mean()
    )
    adversarial = (
        reliability_weighted_distance(semantic_image_hash, anchors, reliability).mean()
        + reliability_weighted_distance(adversarial_text_hash, anchors, reliability).mean()
    )
    return clean + float(lambda_adversarial) * adversarial


def frequency_invariance_loss(
    irrelevant_image_hash: Tensor,
    clean_image_hash: Tensor,
) -> Tensor:
    bit = clean_image_hash.shape[1]
    return (irrelevant_image_hash - clean_image_hash.detach()).square().sum(dim=1).mean() / bit


@dataclass
class LossComponents:
    original: Tensor
    distillation: Tensor
    quantization: Tensor
    anchor: Tensor
    frequency: Tensor
    total: Tensor

    def detached(self) -> Dict[str, float]:
        return {
            "original": float(self.original.detach()),
            "distillation": float(self.distillation.detach()),
            "quantization": float(self.quantization.detach()),
            "anchor": float(self.anchor.detach()),
            "frequency": float(self.frequency.detach()),
            "total": float(self.total.detach()),
        }


def compute_sifs_objective(
    *,
    clean_image_hash: Tensor,
    clean_text_hash: Tensor,
    semantic_image_hash: Tensor,
    irrelevant_image_hash: Tensor,
    adversarial_text_hash: Tensor,
    teacher_image_hash: Tensor,
    teacher_text_hash: Tensor,
    anchors: Tensor,
    reliability: Tensor,
    labels: Tensor,
    lambda_adversarial: float,
    lambda_anchor: float,
    lambda_frequency: float,
    lambda_distillation: float,
    lambda_quantization: float,
    original_loss: Tensor | None = None,
) -> LossComponents:
    original = (
        pairwise_logistic_hash_loss(clean_image_hash, clean_text_hash, labels)
        if original_loss is None
        else original_loss
    )
    if original.ndim != 0:
        original = original.mean()
    distillation = representation_distillation_loss(
        clean_image_hash, clean_text_hash, teacher_image_hash, teacher_text_hash
    )
    quantization = quantization_loss(clean_image_hash, clean_text_hash)
    anchor = anchor_robustness_loss(
        clean_image_hash,
        clean_text_hash,
        semantic_image_hash,
        adversarial_text_hash,
        anchors,
        reliability,
        lambda_adversarial,
    )
    frequency = frequency_invariance_loss(irrelevant_image_hash, clean_image_hash)
    task = original + lambda_distillation * distillation + lambda_quantization * quantization
    total = task + lambda_anchor * anchor + lambda_frequency * frequency
    return LossComponents(original, distillation, quantization, anchor, frequency, total)
