"""Weak semantic-preserving augmentations used for frequency scoring."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode


@dataclass(frozen=True)
class WeakAugmentation:
    output_size: int
    crop_scale: tuple[float, float] = (0.8, 1.0)
    horizontal_flip_probability: float = 0.5
    color_jitter: float = 0.1
    gaussian_blur_probability: float = 0.2
    gaussian_blur_sigma: tuple[float, float] = (0.1, 1.0)

    def _uniform(self, image: Tensor, low: float, high: float) -> float:
        return float(torch.empty((), device=image.device).uniform_(low, high))

    def __call__(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected a [B, C, H, W] image tensor, got {tuple(images.shape)}")
        views = []
        for image in images:
            top, left, height, width = RandomResizedCrop.get_params(
                image, scale=self.crop_scale, ratio=(0.75, 1.3333333333333333)
            )
            view = TF.resized_crop(
                image,
                top,
                left,
                height,
                width,
                [self.output_size, self.output_size],
                InterpolationMode.BILINEAR,
                antialias=True,
            )
            if self._uniform(image, 0.0, 1.0) < self.horizontal_flip_probability:
                view = TF.hflip(view)
            if self.color_jitter > 0:
                low, high = 1.0 - self.color_jitter, 1.0 + self.color_jitter
                view = TF.adjust_brightness(view, self._uniform(image, low, high))
                view = TF.adjust_contrast(view, self._uniform(image, low, high))
                view = TF.adjust_saturation(view, self._uniform(image, low, high))
            if self._uniform(image, 0.0, 1.0) < self.gaussian_blur_probability:
                sigma = self._uniform(image, *self.gaussian_blur_sigma)
                view = TF.gaussian_blur(view, kernel_size=[5, 5], sigma=[sigma, sigma])
            views.append(view.clamp(0.0, 1.0))
        return torch.stack(views)

