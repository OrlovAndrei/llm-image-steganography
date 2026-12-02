"""Differentiable image -> pixel_values (same layout as Lfm3VlImageProcessor)."""

from __future__ import annotations

import torch

from .common import MERGE_SIZE, PATCH_SIZE


def differentiable_pixel_values(
    image: torch.Tensor,
    resize_to: tuple[int, int] | None = None,
    patch_size: int = PATCH_SIZE,
    merge_size: int = MERGE_SIZE,
    temporal_patch_size: int = 2,
) -> torch.Tensor:
    """Replicates ``Lfm3VlImageProcessor`` with autograd support.

    Args:
        image: ``[3, H, W]`` (or ``[1, 3, H, W]``) float tensor in ``[0, 1]``.
        resize_to: optional ``(H, W)`` the official processor would resize to
            (it enforces at least 256x256). The resize is differentiable and
            its forward values match the uint8 pipeline exactly
            (straight-through quantization).

    Returns:
        ``[num_patches, 1536]`` tensor. ``num_patches = (H/patch)^2``.
    """
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"expected [3, H, W] image, got {tuple(image.shape)}")

    if resize_to is not None and tuple(image.shape[-2:]) != tuple(resize_to):
        import torchvision.transforms.v2.functional as tvF

        resized = tvF.resize(
            image,
            list(resize_to),
            interpolation=tvF.InterpolationMode.BICUBIC,
            antialias=True,
        )
        quantized = (resized * 255).round().clamp(0, 255) / 255
        image = resized + (quantized - resized).detach()

    # do_rescale + do_normalize with mean=std=0.5
    x = image * 2.0 - 1.0

    channels, height, width = x.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    if grid_h * patch_size != height or grid_w * patch_size != width:
        raise ValueError(
            f"H and W must be divisible by patch_size={patch_size}, got {height}x{width}"
        )

    x = x.reshape(
        channels,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # [gh/merge, gw/merge, merge, merge, C, p, p]
    x = x.permute(1, 4, 2, 5, 0, 3, 6)
    # static image: the frame is duplicated along the temporal axis
    x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
    return x.reshape(
        grid_h * grid_w,
        channels * temporal_patch_size * patch_size * patch_size,
    )


def patchify_reference(processor, image: torch.Tensor) -> torch.Tensor:
    """Reference implementation through the official processor (no gradients)."""
    from .common import tensor_to_pil

    with torch.no_grad():
        out = processor.image_processor(images=tensor_to_pil(image), return_tensors="pt")
    return out["pixel_values"]


def image_from_logits(w: torch.Tensor) -> torch.Tensor:
    """Unconstrained parameter -> valid image in [0, 1]."""
    return torch.sigmoid(w)


def logits_from_image(image: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`image_from_logits` (clamped to avoid infinities)."""
    eps = 1e-4
    p = image.clamp(eps, 1 - eps)
    return torch.log(p / (1 - p))


def quantize_uint8_st(image: torch.Tensor) -> torch.Tensor:
    """Straight-through 8-bit quantization (matches the saved PNG exactly).

    Forward values become ``floor(x*255)/255`` like ``tensor_to_pil``; the
    gradient passes through unchanged.
    """
    q = torch.round(image.clamp(0, 1) * 255) / 255
    return image + (q - image).detach()


__all__ = [
    "differentiable_pixel_values",
    "patchify_reference",
    "image_from_logits",
    "logits_from_image",
    "quantize_uint8_st",
]
