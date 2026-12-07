"""Preprocessing, augmentation, and batch mixing transforms for Issue #32 experiments."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .architecture import IMAGENET_MEAN, IMAGENET_STD


def eval_resize_size(image_size: int, crop_pct: float = 0.875) -> int:
    """Compute the deterministic resize shorter-side before center cropping."""
    if (type(image_size) is not int or image_size < 16
            or type(crop_pct) not in (int, float) or not 0.5 <= crop_pct <= 1.0):
        raise ValueError(f"Invalid image_size={image_size} or crop_pct={crop_pct}")
    return int(round(image_size / crop_pct))


def build_train_transform(
    image_size: int = 384,
    *,
    randaugment_num_ops: int = 2,
    randaugment_magnitude: int = 7,
) -> transforms.Compose:
    """Build training augmentation pipeline."""
    ops: list[Any] = [
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.7, 1.0),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    if randaugment_num_ops > 0:
        ops.append(
            transforms.RandAugment(
                num_ops=randaugment_num_ops,
                magnitude=randaugment_magnitude,
                interpolation=InterpolationMode.BICUBIC,
            )
        )
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(ops)


def build_eval_transform(
    image_size: int = 384,
    *,
    crop_pct: float = 0.875,
) -> transforms.Compose:
    """Build deterministic evaluation preprocessing pipeline."""
    resize_size = eval_resize_size(image_size, crop_pct)
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int = 25,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 0.5,
    mix_prob: float = 0.5,
    label_smoothing: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return possibly mixed images and soft one-hot target distributions."""
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    if label_smoothing > 0.0:
        one_hot = one_hot * (1.0 - label_smoothing) + label_smoothing / num_classes

    if (images.size(0) < 2 or mix_prob <= 0 or max(mixup_alpha, cutmix_alpha) <= 0
            or torch.rand(1).item() >= mix_prob):
        return images, one_hot

    use_cutmix = cutmix_alpha > 0.0 and (mixup_alpha <= 0.0 or torch.rand(1).item() >= 0.5)
    perm = torch.randperm(images.size(0), device=images.device)

    if use_cutmix:
        beta = torch.distributions.Beta(cutmix_alpha, cutmix_alpha)
        lam = float(beta.sample().item())
        _, _, h, w = images.shape
        cut_rat = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        cx = int(torch.randint(0, w, (1,)).item())
        cy = int(torch.randint(0, h, (1,)).item())
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
    else:
        beta = torch.distributions.Beta(mixup_alpha, mixup_alpha)
        lam = float(beta.sample().item())
        mixed = lam * images + (1.0 - lam) * images[perm]

    mixed_targets = lam * one_hot + (1.0 - lam) * one_hot[perm]
    return mixed, mixed_targets
