"""Factories for datasets, loaders, and model architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import BertCollator, SIFSDataset, build_image_transforms, load_arrays
from .models import DAPHBertHashNet, build_hash_model, load_model_checkpoint
from .utils import seed_worker


@dataclass(frozen=True)
class LoaderBundle:
    train: DataLoader
    anchors: DataLoader
    query: DataLoader
    database: DataLoader
    train_dataset: SIFSDataset
    text_dimension: Optional[int]


def create_loaders(
    config: ExperimentConfig,
    *,
    sifs_adaptation: bool = False,
) -> LoaderBundle:
    data = config.data
    bundle = load_arrays(
        data.name,
        data.root,
        file_name=data.manifest,
    )
    if not bundle.is_raw_image:
        raise ValueError(
            "The model runtime and SIFS frequency operations require raw images. "
            "Prepared VGG feature arrays are supported by load_arrays for legacy "
            "data inspection only."
        )
    if config.model.type == "daph_bert" and not bundle.has_raw_text:
        raise ValueError(
            "model.type=daph_bert requires raw text from a JSONL manifest. "
            "Use model.type=legacy_mlp only with raw images and numeric text features."
        )

    train_transform, eval_transform = build_image_transforms(data.image_size)
    split_kwargs = {}
    if bundle.manifest_splits is None:
        split_kwargs = {"query_size": data.query_size, "train_size": data.train_size}
    effective_train_transform = eval_transform if sifs_adaptation else train_transform
    train_dataset = SIFSDataset(
        bundle,
        "train",
        train_transform=effective_train_transform,
        eval_transform=eval_transform,
        **split_kwargs,
    )
    # The anchor pass must be deterministic and share the exact train indices.
    anchor_dataset = SIFSDataset(
        bundle,
        "train",
        train_transform=eval_transform,
        eval_transform=eval_transform,
        **split_kwargs,
    )
    query_dataset = SIFSDataset(
        bundle,
        "query",
        train_transform=train_transform,
        eval_transform=eval_transform,
        **split_kwargs,
    )
    database_dataset = SIFSDataset(
        bundle,
        "database",
        train_transform=train_transform,
        eval_transform=eval_transform,
        **split_kwargs,
    )

    collate_fn = None
    if bundle.has_raw_text:
        collate_fn = BertCollator(
            config.model.bert_model,
            max_length=data.max_text_length,
            local_files_only=config.model.bert_local_files_only,
        )
        # Fail before worker startup if tokenizer files are missing.
        _ = collate_fn.tokenizer

    generator = torch.Generator().manual_seed(config.training.seed)
    common = dict(
        batch_size=config.training.batch_size,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        worker_init_fn=seed_worker,
        collate_fn=collate_fn,
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        drop_last=False,
        persistent_workers=data.num_workers > 0,
        **common,
    )
    anchor_loader = DataLoader(
        anchor_dataset, shuffle=False, drop_last=False, persistent_workers=False, **common
    )
    query_loader = DataLoader(
        query_dataset, shuffle=False, drop_last=False, persistent_workers=False, **common
    )
    database_loader = DataLoader(
        database_dataset, shuffle=False, drop_last=False, persistent_workers=False, **common
    )
    text_dimension = None if bundle.has_raw_text else int(bundle.text.shape[1])
    return LoaderBundle(
        train_loader,
        anchor_loader,
        query_loader,
        database_loader,
        train_dataset,
        text_dimension,
    )


def create_model(
    config: ExperimentConfig,
    *,
    text_dimension: Optional[int],
    initialize_backbones: bool,
) -> nn.Module:
    model = config.model
    if model.type == "daph_bert":
        if model.backbone.lower() not in {"resnet50", "rn50"}:
            raise ValueError("The paper DAPH-BERT setting uses model.backbone=resnet50")
        return DAPHBertHashNet(
            bit=model.bit,
            bert_model_name=model.bert_model,
            initialize_backbones=initialize_backbones,
            local_files_only=model.bert_local_files_only,
        )
    if model.type == "legacy_mlp":
        if text_dimension is None:
            raise ValueError("legacy_mlp requires numeric text features")
        return build_hash_model(
            backbone=model.backbone,
            text_dim=text_dimension,
            hidden_dim=model.hidden_dim,
            bit=model.bit,
        )
    raise ValueError("model.type must be either 'daph_bert' or 'legacy_mlp'")


def load_checkpoint_if_configured(model: nn.Module, config: ExperimentConfig) -> object:
    checkpoint = config.model.checkpoint
    if not checkpoint:
        raise ValueError(
            "A pretrained no-defense checkpoint is required for post-hoc SIFS adaptation. "
            "Set model.checkpoint in YAML or pass --checkpoint."
        )
    return load_model_checkpoint(
        model,
        checkpoint,
        strict=config.model.checkpoint_strict,
        map_location="cpu",
    )
