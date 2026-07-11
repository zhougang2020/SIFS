"""Fast, differentiable orthonormal discrete cosine transforms.

The transforms implement a type-II DCT with ``norm="ortho"`` and its exact
inverse.  The FFT factorization keeps image-frequency operations at
``O(N log N)`` rather than materializing dense transform matrices.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor


_TwiddleKey = Tuple[int, int, str, int | None, torch.dtype]
_TWIDDLE_CACHE: Dict[_TwiddleKey, tuple[Tensor, Tensor]] = {}


def _working_tensor(x: Tensor) -> tuple[Tensor, torch.dtype]:
    if not x.dtype.is_floating_point:
        raise TypeError(f"DCT requires a floating-point tensor, got {x.dtype}")
    original_dtype = x.dtype
    # CPU FFT and many CUDA FFT sizes do not support half precision.  Computing
    # the transform in float32 is also materially more accurate for twiddles.
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    return x, original_dtype


def _twiddle(
    length: int,
    sign: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    if length <= 0:
        raise ValueError(f"DCT length must be positive, got {length}")
    key = (length, sign, device.type, device.index, dtype)
    cached = _TWIDDLE_CACHE.get(key)
    if cached is not None:
        return cached
    phase = sign * torch.pi * torch.arange(length, device=device, dtype=dtype)
    phase = phase / (2.0 * length)
    result = (torch.cos(phase), torch.sin(phase))
    _TWIDDLE_CACHE[key] = result
    return result


def _orthonormal_scale(length: int, reference: Tensor) -> Tensor:
    scale = torch.full(
        (length,),
        (2.0 / length) ** 0.5,
        device=reference.device,
        dtype=reference.dtype,
    )
    scale[0] = length ** -0.5
    return scale


def clear_dct_cache() -> None:
    """Release cached FFT twiddle factors."""
    _TWIDDLE_CACHE.clear()


def dct_1d(x: Tensor, dim: int = -1) -> Tensor:
    """Apply an orthonormal type-II DCT along ``dim``.

    Args:
        x: Floating-point input tensor.
        dim: Dimension to transform.

    Returns:
        A tensor with the same shape, device, and dtype as ``x``.
    """
    if x.ndim == 0:
        raise ValueError("DCT input must have at least one dimension")
    dim = dim % x.ndim
    moved = x.movedim(dim, -1)
    work, original_dtype = _working_tensor(moved)
    length = work.shape[-1]
    if length == 0:
        raise ValueError("DCT cannot transform an empty dimension")

    # Even samples followed by reversed odd samples turn a DCT-II into one FFT.
    reordered = torch.cat((work[..., ::2], work[..., 1::2].flip(-1)), dim=-1)
    spectrum = torch.fft.fft(reordered, dim=-1)
    cosine, sine = _twiddle(
        length, -1, device=work.device, dtype=work.dtype
    )
    unnormalized = spectrum.real * cosine - spectrum.imag * sine
    transformed = unnormalized * _orthonormal_scale(length, work)
    return transformed.to(dtype=original_dtype).movedim(-1, dim)


def idct_1d(x: Tensor, dim: int = -1) -> Tensor:
    """Invert :func:`dct_1d` along ``dim``."""
    if x.ndim == 0:
        raise ValueError("IDCT input must have at least one dimension")
    dim = dim % x.ndim
    moved = x.movedim(dim, -1)
    work, original_dtype = _working_tensor(moved)
    length = work.shape[-1]
    if length == 0:
        raise ValueError("IDCT cannot transform an empty dimension")

    unnormalized = work / _orthonormal_scale(length, work)
    real_part = unnormalized
    imaginary_part = torch.cat(
        (torch.zeros_like(unnormalized[..., :1]), -unnormalized.flip(-1)[..., :-1]),
        dim=-1,
    )
    cosine, sine = _twiddle(
        length, 1, device=work.device, dtype=work.dtype
    )
    spectrum_real = real_part * cosine - imaginary_part * sine
    spectrum_imag = real_part * sine + imaginary_part * cosine
    reordered = torch.fft.ifft(
        torch.complex(spectrum_real, spectrum_imag), dim=-1
    ).real

    restored = torch.empty_like(reordered)
    even_count = length - length // 2
    restored[..., ::2] = reordered[..., :even_count]
    restored[..., 1::2] = reordered.flip(-1)[..., : length // 2]
    return restored.to(dtype=original_dtype).movedim(-1, dim)


def dct_2d(x: Tensor) -> Tensor:
    """Apply a channel-wise orthonormal DCT-II to the final two dimensions.

    Leading dimensions are preserved, so accepted shapes include ``(H, W)``,
    ``(C, H, W)``, and ``(N, C, H, W)``.
    """
    if x.ndim < 2:
        raise ValueError("A 2-D DCT requires at least two input dimensions")
    return dct_1d(dct_1d(x, dim=-1), dim=-2)


def idct_2d(x: Tensor) -> Tensor:
    """Invert :func:`dct_2d` over the final two dimensions."""
    if x.ndim < 2:
        raise ValueError("A 2-D IDCT requires at least two input dimensions")
    return idct_1d(idct_1d(x, dim=-1), dim=-2)


__all__ = [
    "clear_dct_cache",
    "dct_1d",
    "idct_1d",
    "dct_2d",
    "idct_2d",
]
