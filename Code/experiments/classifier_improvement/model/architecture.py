"""Classifier experiment model construction and optimizer parameter grouping."""

from __future__ import annotations

import torch
from torch import nn

from wildquest.classifier.backbones import ARCH_REGISTRY, build_backbone as build_experimental_model
from wildquest.classifier.preprocessing import IMAGENET_MEAN, IMAGENET_STD


def split_param_groups(
    model: nn.Module,
    *,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    head_prefix: str = "classifier",
) -> list[dict[str, Any]]:
    """Create AdamW parameter groups with differential LR and norm/bias decay exclusion."""
    head_decay, head_no_decay = [], []
    body_decay, body_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith(head_prefix)
        no_decay = param.ndim < 2 or name.endswith(".bias")
        if is_head:
            (head_no_decay if no_decay else head_decay).append(param)
        else:
            (body_no_decay if no_decay else body_decay).append(param)

    groups = []
    for params, lr, wd in (
        (body_decay, backbone_lr, weight_decay),
        (body_no_decay, backbone_lr, 0.0),
        (head_decay, head_lr, weight_decay),
        (head_no_decay, head_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return groups
