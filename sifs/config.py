"""Configuration loading and validation for SIFS experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class DataConfig:
    name: str = "mirflickr25k"
    root: str = "./data"
    manifest: Optional[str] = None
    train_size: int = 5000
    query_size: int = 2000
    image_size: int = 224
    max_text_length: int = 64
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class ModelConfig:
    type: str = "daph_bert"
    backbone: str = "resnet50"
    bit: int = 64
    hidden_dim: int = 4096
    bert_model: str = "bert-base-uncased"
    bert_local_files_only: bool = False
    checkpoint: Optional[str] = None
    checkpoint_strict: bool = True


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1.0e-4
    weight_decay: float = 5.0e-4
    seed: int = 2026
    device: str = "auto"
    output_dir: str = "./outputs/mirflickr25k_{bit}"
    evaluate_every: int = 1
    map_at: Optional[int] = None


@dataclass
class MethodConfig:
    num_frequency_groups: int = 16
    augmentation_views: int = 4
    mask_update_interval_epochs: int = 5
    gating_margin: float = 0.5
    gating_temperature: float = 0.2
    score_epsilon: float = 1.0e-6
    anchor_epsilon: float = 1.0e-8
    anchor_chunk_size: int = 512
    negative_chunk_size: int = 1024
    image_epsilon: float = 0.03137254901960784  # 8 / 255
    image_step_size: float = 0.00784313725490196  # 2 / 255
    image_attack_steps: int = 7
    text_epsilon: float = 0.05
    text_step_size: float = 0.0125
    text_attack_steps: int = 7
    lambda_adversarial: float = 1.0
    lambda_anchor: float = 1.0
    lambda_frequency: float = 1.0
    lambda_distillation: float = 1.0
    lambda_quantization: float = 0.1


@dataclass
class AugmentationConfig:
    crop_scale_min: float = 0.8
    crop_scale_max: float = 1.0
    horizontal_flip_probability: float = 0.5
    color_jitter: float = 0.1
    gaussian_blur_probability: float = 0.2
    gaussian_blur_sigma_min: float = 0.1
    gaussian_blur_sigma_max: float = 1.0


@dataclass
class DAPHConfig:
    alpha: float = 10.0
    gamma: float = 10.0
    independence_weight: float = 0.01
    balance_weight: float = 0.01


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    method: MethodConfig = field(default_factory=MethodConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    daph: DAPHConfig = field(default_factory=DAPHConfig)

    def validate(self) -> None:
        if self.data.train_size <= 0 or self.data.query_size <= 0:
            raise ValueError("data.train_size and data.query_size must be positive")
        if self.data.image_size <= 0:
            raise ValueError("data.image_size must be positive")
        if self.data.max_text_length <= 0 or self.data.num_workers < 0:
            raise ValueError("data.max_text_length must be positive and num_workers non-negative")
        if self.model.bit <= 0:
            raise ValueError("model.bit must be positive")
        if self.training.epochs <= 0 or self.training.batch_size <= 0:
            raise ValueError("training.epochs and training.batch_size must be positive")
        if self.training.learning_rate <= 0:
            raise ValueError("training.learning_rate must be positive")
        if self.training.weight_decay < 0:
            raise ValueError("training.weight_decay must be non-negative")
        if self.training.evaluate_every <= 0:
            raise ValueError("training.evaluate_every must be positive")
        if self.training.map_at is not None and self.training.map_at <= 0:
            raise ValueError("training.map_at must be positive when specified")
        if self.method.num_frequency_groups <= 0:
            raise ValueError("method.num_frequency_groups must be positive")
        if self.method.augmentation_views <= 0:
            raise ValueError("method.augmentation_views must be positive")
        if self.method.mask_update_interval_epochs <= 0:
            raise ValueError("method.mask_update_interval_epochs must be positive")
        if self.method.gating_temperature <= 0:
            raise ValueError("method.gating_temperature must be positive")
        if self.method.gating_margin < 0:
            raise ValueError("method.gating_margin must be non-negative")
        if self.method.score_epsilon <= 0 or self.method.anchor_epsilon <= 0:
            raise ValueError("method numerical stability constants must be positive")
        if self.method.anchor_chunk_size <= 0 or self.method.negative_chunk_size <= 0:
            raise ValueError("method chunk sizes must be positive")
        if self.method.image_epsilon < 0 or self.method.text_epsilon < 0:
            raise ValueError("attack budgets must be non-negative")
        if self.method.image_step_size <= 0 or self.method.text_step_size <= 0:
            raise ValueError("attack step sizes must be positive")
        if self.method.image_attack_steps < 1 or self.method.text_attack_steps < 1:
            raise ValueError("attack step counts must be at least one")
        loss_weights = (
            self.method.lambda_adversarial,
            self.method.lambda_anchor,
            self.method.lambda_frequency,
            self.method.lambda_distillation,
            self.method.lambda_quantization,
        )
        if any(value < 0 for value in loss_weights):
            raise ValueError("method loss weights must be non-negative")
        if not 0 < self.augmentation.crop_scale_min <= self.augmentation.crop_scale_max <= 1:
            raise ValueError("augmentation crop scale must satisfy 0 < min <= max <= 1")
        if not 0 <= self.augmentation.horizontal_flip_probability <= 1:
            raise ValueError("augmentation horizontal flip probability must be in [0, 1]")
        if not 0 <= self.augmentation.gaussian_blur_probability <= 1:
            raise ValueError("augmentation blur probability must be in [0, 1]")
        if self.augmentation.color_jitter < 0:
            raise ValueError("augmentation.color_jitter must be non-negative")
        if not (
            0 < self.augmentation.gaussian_blur_sigma_min
            <= self.augmentation.gaussian_blur_sigma_max
        ):
            raise ValueError("augmentation blur sigma must satisfy 0 < min <= max")
        daph_weights = (
            self.daph.alpha,
            self.daph.gamma,
            self.daph.independence_weight,
            self.daph.balance_weight,
        )
        if any(value < 0 for value in daph_weights):
            raise ValueError("DAPH weights must be non-negative")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, values: Dict[str, Any], section: str) -> Any:
    allowed = set(instance.__dataclass_fields__)
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in '{section}': {', '.join(unknown)}")
    for key, value in values.items():
        setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML experiment file and reject unknown configuration keys."""
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")

    cfg = ExperimentConfig()
    sections = {
        "data": cfg.data,
        "model": cfg.model,
        "training": cfg.training,
        "method": cfg.method,
        "augmentation": cfg.augmentation,
        "daph": cfg.daph,
    }
    unknown_sections = sorted(set(raw) - set(sections))
    if unknown_sections:
        raise ValueError(f"Unknown configuration sections: {', '.join(unknown_sections)}")
    for name, instance in sections.items():
        values = raw.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"Configuration section '{name}' must be a mapping")
        _merge_dataclass(instance, values, name)
    cfg.validate()
    return cfg
