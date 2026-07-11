"""Post-hoc adversarial adaptation loop for SIFS."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections.abc import Iterable, Mapping
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from .anchors import (
    AnchorBank,
    anchor_discrimination_margin,
    build_anchor_bank,
    reliability_weighted_distance,
)
from .attacks import image_adversarial_views, text_l2_pgd
from .augmentations import WeakAugmentation
from .config import ExperimentConfig
from .daph import DAPHOriginalObjective
from .dct import dct_2d, idct_2d
from .frequency import (
    first_order_frequency_contribution,
    group_expand,
    radial_frequency_groups,
    soft_frequency_gates,
    stable_frequency_scores,
)
from .losses import compute_sifs_objective
from .utils import atomic_torch_save, evaluating


def move_text_batch(batch: Mapping[str, Any], device: torch.device) -> Tensor | Dict[str, Tensor]:
    if "input_ids" in batch:
        return {
            key: batch[key].to(device, non_blocking=True)
            for key in ("input_ids", "attention_mask", "token_type_ids")
            if key in batch
        }
    value = batch.get("text")
    if not isinstance(value, Tensor):
        raise TypeError(
            "A batch must contain tokenized input_ids or a numeric text tensor. "
            "Use BertCollator for raw text manifests."
        )
    return value.to(device, non_blocking=True).float()


class SIFSTrainer:
    """Coordinate anchor construction, frequency masks, attacks, and losses."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: ExperimentConfig,
        *,
        sample_count: int,
        device: torch.device,
        use_daph_objective: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.teacher = copy.deepcopy(model).to(device).eval()
        self.teacher.requires_grad_(False)
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.sample_count = int(sample_count)
        self.global_step = 0
        self.base_checkpoint_sha256: Optional[str] = None
        self.anchor_bank: Optional[AnchorBank] = None
        self.anchor_labels: Optional[Tensor] = None
        self._group_map: Optional[Tensor] = None
        groups = config.method.num_frequency_groups
        self.semantic_mask_cache = torch.zeros(sample_count, groups)
        self.irrelevant_mask_cache = torch.zeros(sample_count, groups)
        self.mask_valid = torch.zeros(sample_count, dtype=torch.bool)
        aug = config.augmentation
        self.weak_augmentation = WeakAugmentation(
            output_size=config.data.image_size,
            crop_scale=(aug.crop_scale_min, aug.crop_scale_max),
            horizontal_flip_probability=aug.horizontal_flip_probability,
            color_jitter=aug.color_jitter,
            gaussian_blur_probability=aug.gaussian_blur_probability,
            gaussian_blur_sigma=(aug.gaussian_blur_sigma_min, aug.gaussian_blur_sigma_max),
        )
        self.daph_objective: Optional[DAPHOriginalObjective]
        if use_daph_objective:
            daph = config.daph
            self.daph_objective = DAPHOriginalObjective(
                sample_count,
                config.model.bit,
                alpha=daph.alpha,
                gamma=daph.gamma,
                independence_weight=daph.independence_weight,
                balance_weight=daph.balance_weight,
            ).to(device)
        else:
            self.daph_objective = None

    def _ensure_group_map(self, images: Tensor) -> Tensor:
        height, width = images.shape[-2:]
        if self._group_map is None or tuple(self._group_map.shape) != (height, width):
            self._group_map = radial_frequency_groups(
                height,
                width,
                self.config.method.num_frequency_groups,
                device=self.device,
            )
        return self._group_map

    @torch.no_grad()
    def _cache_teacher_text(self, loader: Iterable) -> Tuple[Tensor, Tensor]:
        text_hashes = torch.empty(self.sample_count, self.config.model.bit)
        labels: Optional[Tensor] = None
        seen = torch.zeros(self.sample_count, dtype=torch.bool)
        self.teacher.eval()
        for batch in loader:
            indices = batch["anchor_index"].long().cpu()
            if indices.min() < 0 or indices.max() >= self.sample_count:
                raise IndexError("anchor_index is outside the training-set anchor bank")
            text = move_text_batch(batch, self.device)
            hashes = self.teacher.forward_txt(text).detach().cpu()
            batch_labels = batch["label"].float().cpu()
            if labels is None:
                labels = torch.empty(self.sample_count, batch_labels.shape[1])
            text_hashes[indices] = hashes
            labels[indices] = batch_labels
            seen[indices] = True
        if labels is None or not bool(seen.all()):
            missing = int((~seen).sum())
            raise RuntimeError(f"Anchor loader did not cover the complete training set ({missing} missing)")
        return text_hashes, labels

    def prepare_anchor_bank(
        self,
        loader: Iterable,
        cache_path: str | Path,
        *,
        force: bool = False,
    ) -> AnchorBank:
        """Load a validated training-only anchor cache or build it offline."""
        cache_path = Path(cache_path)
        metadata = self._anchor_cache_metadata(loader)
        if cache_path.is_file() and not force:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            required = {"codes", "reliability", "evidence", "labels", "metadata"}
            if not isinstance(payload, dict) or not required.issubset(payload):
                raise ValueError(f"Invalid anchor cache: {cache_path}")
            if payload["metadata"] != metadata:
                raise ValueError(
                    "Anchor cache does not match the current base checkpoint, labels, "
                    "or training order. Re-run with --force-anchors."
                )
            bank = AnchorBank(payload["codes"], payload["reliability"], payload["evidence"])
            labels = payload["labels"]
            if len(bank) != self.sample_count or bank.codes.shape[1] != self.config.model.bit:
                raise ValueError(
                    f"Anchor cache shape {tuple(bank.codes.shape)} does not match "
                    f"expected ({self.sample_count}, {self.config.model.bit})"
                )
        else:
            text_hashes, labels = self._cache_teacher_text(loader)
            bank = build_anchor_bank(
                text_hashes.to(self.device),
                labels.to(self.device),
                block_size=self.config.method.anchor_chunk_size,
                eps=self.config.method.anchor_epsilon,
            ).to("cpu")
            atomic_torch_save(
                {
                    "codes": bank.codes,
                    "reliability": bank.reliability,
                    "evidence": bank.evidence,
                    "labels": labels,
                    "metadata": metadata,
                },
                cache_path,
            )
        self.anchor_bank = bank.to(self.device)
        self.anchor_labels = labels.to(self.device)
        return bank

    @staticmethod
    def _file_digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _anchor_cache_metadata(self, loader: Iterable) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {
            "version": 2,
            "sample_count": self.sample_count,
            "bit": self.config.model.bit,
            "dataset": self.config.data.name,
            "model_type": self.config.model.type,
            "bert_model": self.config.model.bert_model,
            "max_text_length": self.config.data.max_text_length,
        }
        checkpoint = self.config.model.checkpoint
        if checkpoint:
            checkpoint_path = Path(checkpoint).expanduser().resolve()
            if checkpoint_path.is_file():
                self.base_checkpoint_sha256 = self._file_digest(checkpoint_path)
                metadata["checkpoint_sha256"] = self.base_checkpoint_sha256

        dataset = getattr(loader, "dataset", None)
        bundle = getattr(dataset, "bundle", None)
        indices = getattr(dataset, "indices", None)
        labels = getattr(bundle, "labels", None)
        text_values = getattr(bundle, "text", None)
        if indices is not None:
            index_digest = hashlib.sha256(indices.tobytes()).hexdigest()
            metadata["train_indices_sha256"] = index_digest
        if labels is not None and indices is not None:
            selected = labels[indices]
            metadata["train_labels_sha256"] = hashlib.sha256(
                selected.tobytes(order="C")
            ).hexdigest()
        if bundle is not None and getattr(bundle, "has_raw_text", False):
            metadata["manifest_sha256"] = [
                self._file_digest(Path(path)) for path in bundle.source_files
            ]
        elif text_values is not None and indices is not None:
            selected_text = text_values[indices]
            metadata["train_text_sha256"] = hashlib.sha256(
                selected_text.tobytes(order="C")
            ).hexdigest()

        collate_fn = getattr(loader, "collate_fn", None)
        tokenizer = getattr(collate_fn, "tokenizer", None)
        if tokenizer is not None:
            tokenizer_payload = {
                "class": tokenizer.__class__.__qualname__,
                "vocab": tokenizer.get_vocab(),
                "special_tokens": tokenizer.special_tokens_map,
                "model_max_length": tokenizer.model_max_length,
                "init_kwargs": getattr(tokenizer, "init_kwargs", {}),
            }
            serialized = json.dumps(
                tokenizer_payload,
                sort_keys=True,
                default=str,
                separators=(",", ":"),
            ).encode("utf-8")
            metadata["tokenizer_sha256"] = hashlib.sha256(serialized).hexdigest()
            try:
                metadata["transformers_version"] = importlib_metadata.version(
                    "transformers"
                )
            except importlib_metadata.PackageNotFoundError:
                metadata["transformers_version"] = "unavailable"
        return metadata

    @torch.no_grad()
    def initialize_daph_objective(
        self,
        loader: Iterable,
        state_dict: Optional[Mapping[str, Tensor]] = None,
    ) -> None:
        """Restore DAPH buffers or initialize them from the frozen base model."""
        if self.daph_objective is None:
            return
        if state_dict is not None:
            self.daph_objective.load_state_dict(state_dict)
            return

        seen = torch.zeros(self.sample_count, dtype=torch.bool)
        self.teacher.eval()
        for batch in loader:
            indices = batch["anchor_index"].long().to(self.device)
            images = batch["image"].to(self.device, non_blocking=True).float()
            text = move_text_batch(batch, self.device)
            image_hash = self.teacher.forward_img(images)
            text_hash = self.teacher.forward_txt(text)
            self.daph_objective.image_memory[indices] = image_hash
            self.daph_objective.text_memory[indices] = text_hash
            self.daph_objective.image_binary[indices] = torch.where(
                image_hash >= 0, torch.ones_like(image_hash), -torch.ones_like(image_hash)
            )
            self.daph_objective.text_binary[indices] = torch.where(
                text_hash >= 0, torch.ones_like(text_hash), -torch.ones_like(text_hash)
            )
            seen[indices.cpu()] = True
        if not bool(seen.all()):
            missing = int((~seen).sum())
            raise RuntimeError(f"DAPH initialization did not cover the training set ({missing} missing)")
        self.daph_objective.update_binary_codes()

    def _require_anchors(self) -> Tuple[AnchorBank, Tensor]:
        if self.anchor_bank is None or self.anchor_labels is None:
            raise RuntimeError("Call prepare_anchor_bank before training")
        return self.anchor_bank, self.anchor_labels

    def estimate_frequency_masks(
        self,
        images: Tensor,
        labels: Tensor,
        anchors: Tensor,
        reliability: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Estimate two-sided frequency gates from augmentation-stable margins."""
        bank, bank_labels = self._require_anchors()
        group_map = self._ensure_group_map(images)
        contributions = []
        with evaluating(self.model):
            for _ in range(self.config.method.augmentation_views):
                view = self.weak_augmentation(images).detach()
                frequencies = dct_2d(view).detach().requires_grad_(True)
                reconstruction = idct_2d(frequencies)
                hashes = self.model.forward_img(reconstruction)
                margin = anchor_discrimination_margin(
                    hashes,
                    anchors,
                    reliability,
                    bank.codes,
                    bank.reliability,
                    query_labels=labels,
                    anchor_labels=bank_labels,
                    block_size=self.config.method.negative_chunk_size,
                    eps=self.config.method.anchor_epsilon,
                )
                gradient = torch.autograd.grad(margin.sum(), frequencies, only_inputs=True)[0]
                contributions.append(
                    first_order_frequency_contribution(
                        frequencies.detach(), gradient.detach(), group_map, channel_dim=-3
                    )
                )
        stable = stable_frequency_scores(
            torch.stack(contributions), eta=self.config.method.score_epsilon
        )
        return soft_frequency_gates(
            stable,
            margin=self.config.method.gating_margin,
            temperature=self.config.method.gating_temperature,
        )

    def _get_masks(
        self,
        images: Tensor,
        labels: Tensor,
        indices: Tensor,
        anchors: Tensor,
        reliability: Tensor,
        *,
        refresh: bool,
    ) -> Tuple[Tensor, Tensor]:
        cpu_indices = indices.detach().long().cpu()
        missing = ~self.mask_valid[cpu_indices]
        update = torch.ones_like(missing) if refresh else missing
        if bool(update.any()):
            positions = update.nonzero(as_tuple=False).flatten().to(images.device)
            semantic, irrelevant = self.estimate_frequency_masks(
                images[positions], labels[positions], anchors[positions], reliability[positions]
            )
            updated_indices = cpu_indices[update]
            self.semantic_mask_cache[updated_indices] = semantic.detach().cpu()
            self.irrelevant_mask_cache[updated_indices] = irrelevant.detach().cpu()
            self.mask_valid[updated_indices] = True
        return (
            self.semantic_mask_cache[cpu_indices].to(self.device),
            self.irrelevant_mask_cache[cpu_indices].to(self.device),
        )

    def _adversarial_text(
        self,
        text: Tensor | Dict[str, Tensor],
        anchors: Tensor,
        reliability: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor] | None]:
        method = self.config.method
        if isinstance(text, dict):
            if not hasattr(self.model, "word_embeddings") or not hasattr(
                self.model, "forward_txt_embeddings"
            ):
                raise TypeError("The selected model does not expose a BERT embedding attack path")
            embeddings = self.model.word_embeddings(text["input_ids"]).detach()

            def objective(adversarial_embeddings: Tensor) -> Tensor:
                hashes = self.model.forward_txt_embeddings(
                    adversarial_embeddings,
                    attention_mask=text.get("attention_mask"),
                    token_type_ids=text.get("token_type_ids"),
                )
                return reliability_weighted_distance(
                    hashes, anchors, reliability, eps=method.anchor_epsilon
                )

            result = text_l2_pgd(
                embeddings,
                objective,
                epsilon=method.text_epsilon,
                step_size=method.text_step_size,
                steps=method.text_attack_steps,
                return_delta=True,
            )
            assert isinstance(result, tuple)
            _, delta = result
            return delta, text

        def vector_objective(adversarial_features: Tensor) -> Tensor:
            return reliability_weighted_distance(
                self.model.forward_txt(adversarial_features),
                anchors,
                reliability,
                eps=method.anchor_epsilon,
            )

        adversarial = text_l2_pgd(
            text,
            vector_objective,
            epsilon=method.text_epsilon,
            step_size=method.text_step_size,
            steps=method.text_attack_steps,
        )
        assert isinstance(adversarial, Tensor)
        return adversarial, None

    def train_step(self, batch: Mapping[str, Any], *, refresh_masks: bool) -> Dict[str, float]:
        bank, _ = self._require_anchors()
        indices = batch["anchor_index"].long().to(self.device)
        images = batch["image"].to(self.device, non_blocking=True).float()
        labels = batch["label"].to(self.device, non_blocking=True).float()
        text = move_text_batch(batch, self.device)
        anchors = bank.codes[indices]
        reliability = bank.reliability[indices]
        semantic_groups, irrelevant_groups = self._get_masks(
            images,
            labels,
            indices,
            anchors,
            reliability,
            refresh=refresh_masks,
        )
        group_map = self._ensure_group_map(images)
        semantic_mask = group_expand(semantic_groups, group_map)
        irrelevant_mask = group_expand(irrelevant_groups, group_map)

        method = self.config.method
        with evaluating(self.model):
            clean_reference = self.model.forward_img(images).detach()

            def semantic_objective(adversarial_images: Tensor) -> Tensor:
                return reliability_weighted_distance(
                    self.model.forward_img(adversarial_images),
                    anchors,
                    reliability,
                    eps=method.anchor_epsilon,
                )

            def irrelevant_objective(adversarial_images: Tensor) -> Tensor:
                hashes = self.model.forward_img(adversarial_images)
                return (hashes - clean_reference).square().sum(dim=1)

            semantic_images, irrelevant_images = image_adversarial_views(
                images,
                semantic_mask,
                irrelevant_mask,
                semantic_objective,
                irrelevant_objective,
                epsilon=method.image_epsilon,
                step_size=method.image_step_size,
                steps=method.image_attack_steps,
            )
            adversarial_text, token_context = self._adversarial_text(
                text, anchors, reliability
            )

        self.model.train()
        clean_image_hash = self.model.forward_img(images)
        clean_text_hash = self.model.forward_txt(text)
        semantic_image_hash = self.model.forward_img(semantic_images)
        irrelevant_image_hash = self.model.forward_img(irrelevant_images)
        if token_context is None:
            adversarial_text_hash = self.model.forward_txt(adversarial_text)
        else:
            base_embeddings = self.model.word_embeddings(token_context["input_ids"])
            adversarial_text_hash = self.model.forward_txt_embeddings(
                base_embeddings + adversarial_text.detach(),
                attention_mask=token_context.get("attention_mask"),
                token_type_ids=token_context.get("token_type_ids"),
            )
        with torch.no_grad():
            teacher_image_hash = self.teacher.forward_img(images)
            teacher_text_hash = self.teacher.forward_txt(text)

        daph_values = None
        original_loss = None
        if self.daph_objective is not None:
            daph_values = self.daph_objective(
                clean_image_hash, clean_text_hash, labels, indices
            )
            original_loss = daph_values.total
        losses = compute_sifs_objective(
            clean_image_hash=clean_image_hash,
            clean_text_hash=clean_text_hash,
            semantic_image_hash=semantic_image_hash,
            irrelevant_image_hash=irrelevant_image_hash,
            adversarial_text_hash=adversarial_text_hash,
            teacher_image_hash=teacher_image_hash,
            teacher_text_hash=teacher_text_hash,
            anchors=anchors,
            reliability=reliability,
            labels=labels,
            lambda_adversarial=method.lambda_adversarial,
            lambda_anchor=method.lambda_anchor,
            lambda_frequency=method.lambda_frequency,
            lambda_distillation=method.lambda_distillation,
            lambda_quantization=method.lambda_quantization,
            original_loss=original_loss,
        )
        self.optimizer.zero_grad(set_to_none=True)
        losses.total.backward()
        self.optimizer.step()
        self.global_step += 1
        metrics = losses.detached()
        if daph_values is not None:
            metrics.update({f"daph_{key}": value for key, value in daph_values.detached().items()})
        return metrics

    def train_epoch(self, loader: Iterable, epoch: int) -> Dict[str, float]:
        refresh = epoch % self.config.method.mask_update_interval_epochs == 0
        totals: Dict[str, float] = {}
        batches = 0
        for batch in loader:
            values = self.train_step(batch, refresh_masks=refresh)
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value
            batches += 1
        if batches == 0:
            raise RuntimeError("Training loader produced no batches")
        if self.daph_objective is not None:
            self.daph_objective.update_binary_codes()
        return {key: value / batches for key, value in totals.items()}

    def checkpoint_payload(
        self,
        epoch: int,
        data_generator: Optional[torch.Generator] = None,
        *,
        history: Optional[list[Dict[str, Any]]] = None,
        best_metric: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "epoch": int(epoch),
            "global_step": self.global_step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "semantic_mask_cache": self.semantic_mask_cache,
            "irrelevant_mask_cache": self.irrelevant_mask_cache,
            "mask_valid": self.mask_valid,
            "config": self.config.to_dict(),
            "base_checkpoint_sha256": self.base_checkpoint_sha256,
            "history": copy.deepcopy(history) if history is not None else None,
            "best_metric": best_metric,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "data_loader": data_generator.get_state() if data_generator is not None else None,
            },
        }
        if self.daph_objective is not None:
            payload["daph_objective"] = self.daph_objective.state_dict()
        return payload

    def load_training_state(
        self,
        checkpoint: Mapping[str, Any],
        data_generator: Optional[torch.Generator] = None,
    ) -> int:
        saved_config = checkpoint.get("config")
        if isinstance(saved_config, Mapping):
            self._validate_resume_config(saved_config)
        saved_base_sha = checkpoint.get("base_checkpoint_sha256")
        if saved_base_sha != self.base_checkpoint_sha256:
            raise ValueError(
                "Resume checkpoint was created from a different base checkpoint."
            )
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = int(checkpoint.get("global_step", 0))
        for name in ("semantic_mask_cache", "irrelevant_mask_cache", "mask_valid"):
            if name in checkpoint:
                setattr(self, name, checkpoint[name].cpu())
        if self.daph_objective is not None and "daph_objective" in checkpoint:
            self.daph_objective.load_state_dict(checkpoint["daph_objective"])
        rng_state = checkpoint.get("rng_state")
        if isinstance(rng_state, Mapping):
            if rng_state.get("python") is not None:
                random.setstate(rng_state["python"])
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            if rng_state.get("torch") is not None:
                torch.set_rng_state(rng_state["torch"])
            if torch.cuda.is_available() and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
            if data_generator is not None and rng_state.get("data_loader") is not None:
                data_generator.set_state(rng_state["data_loader"])
        return int(checkpoint.get("epoch", -1)) + 1

    def _validate_resume_config(self, saved: Mapping[str, Any]) -> None:
        current = self.config.to_dict()
        comparisons = {
            "model.type": (saved.get("model", {}).get("type"), current["model"]["type"]),
            "model.backbone": (
                saved.get("model", {}).get("backbone"),
                current["model"]["backbone"],
            ),
            "model.bit": (saved.get("model", {}).get("bit"), current["model"]["bit"]),
            "model.bert_model": (
                saved.get("model", {}).get("bert_model"),
                current["model"]["bert_model"],
            ),
            "data.train_size": (
                saved.get("data", {}).get("train_size"),
                current["data"]["train_size"],
            ),
            "data.query_size": (
                saved.get("data", {}).get("query_size"),
                current["data"]["query_size"],
            ),
            "data.image_size": (
                saved.get("data", {}).get("image_size"),
                current["data"]["image_size"],
            ),
            "training.batch_size": (
                saved.get("training", {}).get("batch_size"),
                current["training"]["batch_size"],
            ),
            "training.learning_rate": (
                saved.get("training", {}).get("learning_rate"),
                current["training"]["learning_rate"],
            ),
            "training.weight_decay": (
                saved.get("training", {}).get("weight_decay"),
                current["training"]["weight_decay"],
            ),
            "method": (saved.get("method"), current["method"]),
            "augmentation": (saved.get("augmentation"), current["augmentation"]),
            "daph": (saved.get("daph"), current["daph"]),
        }
        mismatches = [
            f"{name}: checkpoint={old!r}, current={new!r}"
            for name, (old, new) in comparisons.items()
            if old != new
        ]
        if mismatches:
            raise ValueError(
                "Resume configuration is incompatible:\n" + "\n".join(mismatches)
            )
