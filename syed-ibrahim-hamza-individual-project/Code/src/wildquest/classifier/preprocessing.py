"""Deterministic classification preprocessing shared by training and inference."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_resize_size(image_size: int, crop_pct: float = 0.875) -> int:
    """Compute the deterministic resize shorter-side before center cropping."""
    if (type(image_size) is not int or image_size < 16
            or type(crop_pct) not in (int, float) or not 0.5 <= crop_pct <= 1.0):
        raise ValueError(f"Invalid image_size={image_size} or crop_pct={crop_pct}")
    return int(round(image_size / crop_pct))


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
