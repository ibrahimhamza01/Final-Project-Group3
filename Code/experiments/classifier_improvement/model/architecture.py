"""Architecture registry and optimizer parameter grouping for Issue #32 experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torchvision import models
from torchvision.ops import StochasticDepth

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ArchSpec:
    """Specification for a supported torchvision classification backbone."""

    builder_name: str
    weights_attr: str
    family: str


ARCH_REGISTRY: dict[str, ArchSpec] = {
    "convnext_tiny": ArchSpec("convnext_tiny", "ConvNeXt_Tiny_Weights", "convnext"),
    "convnext_small": ArchSpec("convnext_small", "ConvNeXt_Small_Weights", "convnext"),
    "convnext_base": ArchSpec("convnext_base", "ConvNeXt_Base_Weights", "convnext"),
    "efficientnet_v2_s": ArchSpec("efficientnet_v2_s", "EfficientNet_V2_S_Weights", "efficientnet"),
    "efficientnet_v2_m": ArchSpec("efficientnet_v2_m", "EfficientNet_V2_M_Weights", "efficientnet"),
    "efficientnet_b0": ArchSpec("efficientnet_b0", "EfficientNet_B0_Weights", "efficientnet"),
    "swin_s": ArchSpec("swin_s", "Swin_S_Weights", "swin"),
    "swin_b": ArchSpec("swin_b", "Swin_B_Weights", "swin"),
}


def build_experimental_model(
    arch: str,
    *,
    num_classes: int = 25,
    pretrained: bool = True,
    drop_path_rate: float = 0.2,
    dropout: float = 0.2,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a supported classification model and return its provenance metadata."""
    if arch not in ARCH_REGISTRY:
        supported = ", ".join(sorted(ARCH_REGISTRY))
        raise ValueError(f"Unsupported architecture {arch!r}. Choose from: {supported}")

    spec = ARCH_REGISTRY[arch]
    builder = getattr(models, spec.builder_name)
    weights_enum = getattr(models, spec.weights_attr) if pretrained else None
    weights = weights_enum.IMAGENET1K_V1 if weights_enum is not None else None

    kwargs: dict[str, Any] = {"weights": weights}
    if spec.family in {"convnext", "efficientnet"}:
        kwargs["stochastic_depth_prob"] = drop_path_rate
    if spec.family in {"efficientnet", "swin"}:
        kwargs["dropout"] = dropout

    model = builder(**kwargs)
    if spec.family == "swin":
        # The torchvision Swin factories fix their maximum depth drop probability.
        layers = [module for module in model.modules() if isinstance(module, StochasticDepth)]
        factory_max = max(layer.p for layer in layers)
        for layer in layers:
            layer.p *= drop_path_rate / factory_max
    head_prefix = _replace_head(model, spec.family, num_classes=num_classes, dropout=dropout)

    metadata = {
        "arch": arch,
        "family": spec.family,
        "num_classes": num_classes,
        "pretrained": pretrained,
        "weights_provenance": str(weights) if weights is not None else "random_init",
        "drop_path_rate": drop_path_rate,
        "dropout": dropout,
        "head_prefix": head_prefix,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return model, metadata


def _replace_head(model: nn.Module, family: str, *, num_classes: int, dropout: float) -> str:
    if family == "convnext":
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(in_features, num_classes),
        )
        return "classifier.2"
    if family == "efficientnet":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return "classifier.1"
    if family == "swin":
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        return "head"
    raise ValueError(f"Unhandled architecture family: {family}")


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
