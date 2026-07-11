"""Reference hashing network compatible with the legacy checkpoint layout.

The data pipeline returns RGB images in the physical ``[0, 1]`` pixel range.
ImageNet normalization therefore lives inside :class:`HashNet`; this keeps DCT
scoring and adversarial projection in an unambiguous pixel space.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Tuple

import torch
from torch import Tensor, nn
from torchvision import models


class TextNet(nn.Module):
    """Three-layer MLP text encoder used by the reference hash model."""

    def __init__(self, text_dim: int, hidden_dim: int, bit: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, bit),
            nn.Tanh(),
        )

    def forward(self, text: Tensor) -> Tensor:
        return self.net(text)


class _AlexNetBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.alexnet(weights=None)
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(*list(base.classifier.children())[:6])

    def forward(self, images: Tensor) -> Tensor:
        features = self.features(images)
        features = self.avgpool(features)
        return self.classifier(torch.flatten(features, 1))


class _VGG11Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.vgg11(weights=None)
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(*list(base.classifier.children())[:6])

    def forward(self, images: Tensor) -> Tensor:
        features = self.features(images)
        features = self.avgpool(features)
        return self.classifier(torch.flatten(features, 1))


class _ResNetBackbone(nn.Module):
    def __init__(self, depth: int) -> None:
        super().__init__()
        base = models.resnet50(weights=None) if depth == 50 else models.resnet152(weights=None)
        self.encoder = nn.Sequential(*list(base.children())[:-1])

    def forward(self, images: Tensor) -> Tensor:
        return self.encoder(images).flatten(1)


class _InceptionV3Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.inception_v3(weights=None, aux_logits=False)
        base.fc = nn.Identity()
        self.model = base

    def forward(self, images: Tensor) -> Tensor:
        return self.model(images)


class _DenseNet161Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.densenet161(weights=None)
        self.features = base.features
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, images: Tensor) -> Tensor:
        return self.pool(self.relu(self.features(images))).flatten(1)


_BACKBONE_DIMS: Dict[str, int] = {
    "alexnet": 4096,
    "vgg11": 4096,
    "resnet50": 2048,
    "resnet152": 2048,
    "inception_v3": 2048,
    "densenet161": 2208,
}

_ALIASES = {
    "alexnet": "alexnet",
    "vgg11": "vgg11",
    "rn50": "resnet50",
    "resnet50": "resnet50",
    "rn152": "resnet152",
    "resnet152": "resnet152",
    "incv3": "inception_v3",
    "inception": "inception_v3",
    "inceptionv3": "inception_v3",
    "inception_v3": "inception_v3",
    "dn161": "densenet161",
    "densenet": "densenet161",
    "densenet161": "densenet161",
}


def _build_backbone(name: str) -> Tuple[nn.Module, int, str]:
    canonical = _ALIASES.get(name.strip().lower())
    if canonical is None:
        choices = ", ".join(sorted(_BACKBONE_DIMS))
        raise ValueError(f"Unknown backbone '{name}'. Available backbones: {choices}")
    if canonical == "alexnet":
        backbone = _AlexNetBackbone()
    elif canonical == "vgg11":
        backbone = _VGG11Backbone()
    elif canonical == "resnet50":
        backbone = _ResNetBackbone(50)
    elif canonical == "resnet152":
        backbone = _ResNetBackbone(152)
    elif canonical == "inception_v3":
        backbone = _InceptionV3Backbone()
    else:
        backbone = _DenseNet161Backbone()
    return backbone, _BACKBONE_DIMS[canonical], canonical


class HashNet(nn.Module):
    """Two-branch deep cross-modal hash model.

    The public ``forward_img`` and ``forward_txt`` methods are the only model
    operations required by the SIFS trainer, making it straightforward to
    replace this reference model with another hashing implementation.
    """

    def __init__(self, backbone: str, text_dim: int, hidden_dim: int, bit: int) -> None:
        super().__init__()
        self.bit = int(bit)
        self.backbone, feature_dim, self.backbone_name = _build_backbone(backbone)
        self.img_hash = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, bit),
            nn.Tanh(),
        )
        self.txt_net = TextNet(text_dim, hidden_dim, bit)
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
            raise ValueError(f"Expected images with shape [B, 3, H, W], got {tuple(images.shape)}")
        normalized = (images - self._image_mean) / self._image_std
        return self.img_hash(self.backbone(normalized))

    def forward_txt(self, text_features: Tensor) -> Tensor:
        return self.txt_net(text_features)

    def forward(self, images: Tensor, text_features: Tensor) -> Tuple[Tensor, Tensor]:
        return self.forward_img(images), self.forward_txt(text_features)

    def encode_image(self, images: Tensor) -> Tensor:
        return self.forward_img(images)

    def encode_text(self, text_features: Tensor) -> Tensor:
        return self.forward_txt(text_features)

    @torch.no_grad()
    def image_codes(self, images: Tensor) -> Tensor:
        hashes = self.forward_img(images)
        return torch.where(hashes >= 0, torch.ones_like(hashes), -torch.ones_like(hashes))

    @torch.no_grad()
    def text_codes(self, text_features: Tensor) -> Tensor:
        hashes = self.forward_txt(text_features)
        return torch.where(hashes >= 0, torch.ones_like(hashes), -torch.ones_like(hashes))


def build_hash_model(backbone: str, text_dim: int, hidden_dim: int, bit: int) -> HashNet:
    return HashNet(backbone=backbone, text_dim=text_dim, hidden_dim=hidden_dim, bit=bit)


def _extract_state_dict(checkpoint: object) -> Mapping[str, Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in ("model", "state_dict", "model_state_dict", "student"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                return value
        if checkpoint and all(isinstance(value, Tensor) for value in checkpoint.values()):
            return checkpoint
    raise ValueError(
        "Checkpoint must be a state_dict or contain one of: model, state_dict, "
        "model_state_dict, student"
    )


def load_model_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> object:
    """Load a plain, legacy, or SIFS checkpoint into ``model``."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)
    cleaned = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }
    incompatible = model.load_state_dict(cleaned, strict=strict)
    if not strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        missing = ", ".join(incompatible.missing_keys) or "none"
        unexpected = ", ".join(incompatible.unexpected_keys) or "none"
        print(f"Checkpoint loaded non-strictly (missing: {missing}; unexpected: {unexpected})")
    return checkpoint
