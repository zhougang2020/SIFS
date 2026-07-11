"""Clean DAPH objective adapted to paired image-text hashes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .anchors import binary_sign


@dataclass(frozen=True)
class DAPHLossValues:
    likelihood: Tensor
    quantization: Tensor
    independence: Tensor
    balance: Tensor
    code_alignment: Tensor
    total: Tensor

    def detached(self) -> Dict[str, float]:
        return {
            name: float(getattr(self, name).detach())
            for name in (
                "likelihood",
                "quantization",
                "independence",
                "balance",
                "code_alignment",
                "total",
            )
        }


class DAPHOriginalObjective(nn.Module):
    """Stateful DAPH loss for the clean task-preservation term.

    Image and text branches take the roles of DAPH's asymmetric top and bottom
    networks. Full-dataset continuous buffers and binary codes are indexed by
    the stable training-set ``anchor_index`` returned by the data loader.
    """

    def __init__(
        self,
        sample_count: int,
        bit: int,
        *,
        alpha: float = 10.0,
        gamma: float = 10.0,
        independence_weight: float = 0.01,
        balance_weight: float = 0.01,
    ) -> None:
        super().__init__()
        if sample_count <= 0 or bit <= 0:
            raise ValueError("sample_count and bit must be positive")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.independence_weight = float(independence_weight)
        self.balance_weight = float(balance_weight)
        self.register_buffer("image_memory", torch.zeros(sample_count, bit))
        self.register_buffer("text_memory", torch.zeros(sample_count, bit))
        self.register_buffer("image_binary", binary_sign(torch.randn(sample_count, bit)))
        self.register_buffer("text_binary", binary_sign(torch.randn(sample_count, bit)))
        self.register_buffer("identity", torch.eye(bit), persistent=False)

    def forward(
        self,
        image_hash: Tensor,
        text_hash: Tensor,
        labels: Tensor,
        indices: Tensor,
    ) -> DAPHLossValues:
        if image_hash.shape != text_hash.shape:
            raise ValueError("image_hash and text_hash must have identical shapes")
        indices = indices.to(device=self.image_memory.device, dtype=torch.long)
        with torch.no_grad():
            self.image_memory[indices] = image_hash.detach()
            self.text_memory[indices] = text_hash.detach()

        semantic = (labels @ labels.t() > 0).to(image_hash.dtype)
        logits = 0.5 * image_hash @ text_hash.t()
        likelihood = (F.softplus(logits) - semantic * logits).mean()

        image_target = self.image_binary[indices]
        text_target = self.text_binary[indices]
        quantization = self.alpha * (
            (image_hash - image_target).square().mean()
            + (text_hash - text_target).square().mean()
        )

        batch_size = image_hash.shape[0]
        image_gram = image_hash.t() @ image_hash / batch_size
        text_gram = text_hash.t() @ text_hash / batch_size
        independence = self.independence_weight * (
            (image_gram - self.identity).square().mean()
            + (text_gram - self.identity).square().mean()
        )
        balance = self.balance_weight * (
            image_hash.sum(dim=0).square().mean()
            + text_hash.sum(dim=0).square().mean()
        )
        code_alignment = self.gamma * (
            image_target - text_target
        ).square().mean().detach()
        total = likelihood + quantization + independence + balance + code_alignment
        return DAPHLossValues(
            likelihood,
            quantization,
            independence,
            balance,
            code_alignment,
            total,
        )

    @torch.no_grad()
    def update_binary_codes(self) -> None:
        self.image_binary.copy_(
            binary_sign(self.alpha * self.image_memory + self.gamma * self.text_binary)
        )
        self.text_binary.copy_(
            binary_sign(self.alpha * self.text_memory + self.gamma * self.image_binary)
        )

