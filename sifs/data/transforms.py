"""Image transforms that preserve the physical ``[0, 1]`` pixel domain."""

from __future__ import annotations

from typing import Tuple

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def build_image_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    train = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(),
        ]
    )
    evaluation = transforms.Compose(
        [
            transforms.Resize(
                image_size + 32,
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.CenterCrop(image_size),
        ]
    )
    return train, evaluation

