"""DAPH-based cross-modal backbone used in the SIFS experiments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torchvision import models


def _require_transformers():
    try:
        from transformers import BertModel
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise ImportError(
            "The DAPH-BERT model requires transformers. Install it with "
            "`pip install transformers`."
        ) from exc
    return BertModel


class DAPHBertHashNet(nn.Module):
    """ResNet-50 image encoder and BERT-base text encoder with hash heads.

    Text hashes use the final hidden state of the ``[CLS]`` token.  The model
    exposes both token-id and ``inputs_embeds`` paths so SIFS can optimize a
    perturbation directly in the BERT word-embedding space.
    """

    def __init__(
        self,
        *,
        bit: int,
        bert_model_name: str = "bert-base-uncased",
        initialize_backbones: bool = True,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        image_weights = models.ResNet50_Weights.IMAGENET1K_V2 if initialize_backbones else None
        image_model = models.resnet50(weights=image_weights)
        image_dimension = image_model.fc.in_features
        image_model.fc = nn.Identity()
        self.image_encoder = image_model

        BertModel = _require_transformers()
        if initialize_backbones:
            self.text_encoder = BertModel.from_pretrained(
                bert_model_name, local_files_only=local_files_only
            )
        else:
            from transformers import AutoConfig, BertConfig

            if bert_model_name in {"bert-base-uncased", "google-bert/bert-base-uncased"}:
                bert_config = BertConfig()
            else:
                bert_config = AutoConfig.from_pretrained(
                    bert_model_name, local_files_only=local_files_only
                )
            self.text_encoder = BertModel(bert_config)

        self.image_hash = nn.Sequential(nn.Linear(image_dimension, bit), nn.Tanh())
        self.text_hash = nn.Sequential(
            nn.Linear(self.text_encoder.config.hidden_size, bit), nn.Tanh()
        )
        self.bit = int(bit)
        self.bert_model_name = bert_model_name
        self.register_buffer(
            "_image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward_img(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected [B, 3, H, W] images, got {tuple(images.shape)}")
        normalized = (images - self._image_mean) / self._image_std
        return self.image_hash(self.image_encoder(normalized))

    @staticmethod
    def _normalize_text_arguments(
        text: Tensor | Mapping[str, Tensor],
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        if isinstance(text, Mapping):
            if "input_ids" not in text:
                raise KeyError("Tokenized text mapping must contain 'input_ids'")
            return text["input_ids"], text.get("attention_mask"), text.get("token_type_ids")
        return text, attention_mask, token_type_ids

    def word_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.text_encoder.get_input_embeddings()(input_ids)

    def forward_txt(
        self,
        text: Tensor | Mapping[str, Tensor],
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
    ) -> Tensor:
        input_ids, attention_mask, token_type_ids = self._normalize_text_arguments(
            text, attention_mask, token_type_ids
        )
        outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return self.text_hash(outputs.last_hidden_state[:, 0])

    def forward_txt_embeddings(
        self,
        embeddings: Tensor,
        *,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
    ) -> Tensor:
        outputs = self.text_encoder(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return self.text_hash(outputs.last_hidden_state[:, 0])

    def forward(
        self, images: Tensor, text: Tensor | Mapping[str, Tensor]
    ) -> Tuple[Tensor, Tensor]:
        return self.forward_img(images), self.forward_txt(text)

    @torch.no_grad()
    def image_codes(self, images: Tensor) -> Tensor:
        hashes = self.forward_img(images)
        return torch.where(hashes >= 0, torch.ones_like(hashes), -torch.ones_like(hashes))

    @torch.no_grad()
    def text_codes(self, text: Tensor | Mapping[str, Tensor]) -> Tensor:
        hashes = self.forward_txt(text)
        return torch.where(hashes >= 0, torch.ones_like(hashes), -torch.ones_like(hashes))


def text_batch_from_mapping(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Tensor]:
    """Move tokenizer outputs from a dataset batch to ``device``."""
    if "input_ids" not in batch:
        raise KeyError("BERT batches must contain input_ids")
    result = {
        "input_ids": batch["input_ids"].to(device, non_blocking=True),
    }
    for key in ("attention_mask", "token_type_ids"):
        value = batch.get(key)
        if value is not None:
            result[key] = value.to(device, non_blocking=True)
    return result
