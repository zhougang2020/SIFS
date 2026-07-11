"""Cross-modal hashing retrieval metrics."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
from torch import Tensor, nn


def binarize(hashes: Tensor) -> Tensor:
    """Map continuous representations to deterministic ``{-1, +1}`` codes."""
    return torch.where(hashes >= 0, torch.ones_like(hashes), -torch.ones_like(hashes))


def hamming_distance(query_codes: Tensor, retrieval_codes: Tensor) -> Tensor:
    if query_codes.ndim == 1:
        query_codes = query_codes.unsqueeze(0)
    if query_codes.shape[1] != retrieval_codes.shape[1]:
        raise ValueError("query and retrieval codes must use the same number of bits")
    bit = retrieval_codes.shape[1]
    return 0.5 * (bit - query_codes @ retrieval_codes.t())


def mean_average_precision(
    query_codes: Tensor,
    retrieval_codes: Tensor,
    query_labels: Tensor,
    retrieval_labels: Tensor,
    top_k: int | None = None,
) -> float:
    """Compute multi-label mAP under Hamming ranking.

    Queries without a relevant retrieval item contribute zero. For ``top_k``,
    only relevant items within the first ``k`` ranks contribute to AP.
    """
    query_codes = query_codes.float().cpu()
    retrieval_codes = retrieval_codes.float().cpu()
    query_labels = query_labels.float().cpu()
    retrieval_labels = retrieval_labels.float().cpu()
    if query_codes.shape[0] != query_labels.shape[0]:
        raise ValueError("query code and label counts differ")
    if retrieval_codes.shape[0] != retrieval_labels.shape[0]:
        raise ValueError("retrieval code and label counts differ")
    retrieval_count = retrieval_codes.shape[0]
    cutoff = retrieval_count if top_k is None else min(int(top_k), retrieval_count)
    if cutoff <= 0:
        raise ValueError("top_k must be positive")

    total_ap = 0.0
    for code, label in zip(query_codes, query_labels):
        relevant = (label.unsqueeze(0) @ retrieval_labels.t() > 0).squeeze(0)
        relevant_count = int(relevant.sum())
        if relevant_count == 0:
            continue
        distances = hamming_distance(code, retrieval_codes).squeeze(0)
        order = torch.argsort(distances, stable=True)[:cutoff]
        ranked_relevance = relevant[order].float()
        hits = ranked_relevance.cumsum(0)
        ranks = torch.arange(1, cutoff + 1, dtype=torch.float32)
        precision = hits / ranks
        denominator = min(relevant_count, cutoff)
        total_ap += float((precision * ranked_relevance).sum() / denominator)
    return total_ap / max(query_codes.shape[0], 1)


def targeted_mean_average_precision(
    query_codes: Tensor,
    retrieval_codes: Tensor,
    target_labels: Tensor,
    retrieval_labels: Tensor,
    top_k: int | None = None,
) -> float:
    """Compute t-MAP by replacing each query label with its attack target."""
    return mean_average_precision(
        query_codes, retrieval_codes, target_labels, retrieval_labels, top_k
    )


@torch.no_grad()
def encode_loader(model: nn.Module, loader: Iterable, device: torch.device) -> Tuple[Tensor, Tensor, Tensor]:
    image_codes, text_codes, labels = [], [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True).float()
        if "input_ids" in batch:
            text = {
                key: batch[key].to(device, non_blocking=True)
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in batch
            }
        else:
            text = batch["text"].to(device, non_blocking=True).float()
        image_codes.append(binarize(model.forward_img(images)).cpu())
        text_codes.append(binarize(model.forward_txt(text)).cpu())
        labels.append(batch["label"].float().cpu())
    return torch.cat(image_codes), torch.cat(text_codes), torch.cat(labels)


def evaluate_cross_modal(
    model: nn.Module,
    query_loader: Iterable,
    database_loader: Iterable,
    device: torch.device,
    top_k: int | None = None,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    query_image, query_text, query_labels = encode_loader(model, query_loader, device)
    database_image, database_text, database_labels = encode_loader(model, database_loader, device)
    image_to_text = mean_average_precision(
        query_image, database_text, query_labels, database_labels, top_k
    )
    text_to_image = mean_average_precision(
        query_text, database_image, query_labels, database_labels, top_k
    )
    model.train(was_training)
    return {
        "image_to_text_map": image_to_text,
        "text_to_image_map": text_to_image,
        "mean_map": 0.5 * (image_to_text + text_to_image),
    }
