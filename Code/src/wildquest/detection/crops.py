"""Prepare source pixels and crop bounded, half-open pixel boxes."""

from collections.abc import Sequence
from math import ceil, floor, isfinite
from pathlib import Path

from PIL import Image, ImageOps

ImageSource = str | Path | Image.Image
PixelBox = tuple[int, int, int, int]


_EXIF_ORIENTATION_TAG = 274


def prepare_image(image: ImageSource) -> Image.Image:
    """Decode a photograph as RGB pixels in its EXIF-corrected orientation."""
    if isinstance(image, Image.Image):
        if image.mode == "RGB" and image.getexif().get(_EXIF_ORIENTATION_TAG, 1) in (1, None):
            image.load()
            return image
        return ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(image) as source:
        prepared = prepare_image(source)
        return prepared.copy() if prepared is source else prepared


def _clip_box(
    box: Sequence[float], size: tuple[int, int], *, normalized: bool = False
) -> PixelBox | None:
    """Convert an XYXY box to a valid half-open integer box, or return None."""
    if not isinstance(box, Sequence):
        return None
    try:
        left, top, right, bottom = box
        if not all(
            not isinstance(value, bool) and isfinite(value)
            for value in (left, top, right, bottom)
        ):
            return None
    except (TypeError, ValueError, OverflowError):
        return None

    width, height = size
    x_limit, y_limit = (1, 1) if normalized else size
    left, top = max(0, left), max(0, top)
    right, bottom = min(x_limit, right), min(y_limit, bottom)
    if normalized:
        left, right = left * width, right * width
        top, bottom = top * height, bottom * height
    if left >= right or top >= bottom:
        return None
    return floor(left), floor(top), ceil(right), ceil(bottom)


def is_valid_pixel_box(box: object, size: tuple[int, int]) -> bool:
    """Check that an integer XYXY box is valid without clipping or rounding."""
    return (isinstance(box, tuple) and len(box) == 4
            and all(type(coordinate) is int for coordinate in box)
            and _clip_box(box, size) == box)


def box_area_ratio(box: PixelBox, size: tuple[int, int]) -> float:
    """Return the fraction of image pixels covered by a half-open pixel box."""
    image_area = size[0] * size[1]
    if image_area <= 0:
        return 0.0
    left, top, right, bottom = box
    width = max(0, right - left)
    height = max(0, bottom - top)
    return (width * height) / image_area


def box_iou(box_a: PixelBox, box_b: PixelBox) -> float:
    """Return Intersection-over-Union for two half-open XYXY pixel boxes."""
    inter_left = max(box_a[0], box_b[0])
    inter_top = max(box_a[1], box_b[1])
    inter_right = min(box_a[2], box_b[2])
    inter_bottom = min(box_a[3], box_b[3])
    if inter_left >= inter_right or inter_top >= inter_bottom:
        return 0.0
    inter_area = (inter_right - inter_left) * (inter_bottom - inter_top)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _validate_padding(padding: float) -> float:
    if isinstance(padding, bool) or not isinstance(padding, (int, float)) or not isfinite(padding) or padding < 0:
        raise ValueError("padding must be a finite non-negative number")
    return float(padding)


def pad_box(box: PixelBox, size: tuple[int, int], padding: float) -> PixelBox:
    """Expand a half-open pixel box by a fraction of its width and height on each side."""
    padding = _validate_padding(padding)
    if padding == 0.0:
        return box
    left, top, right, bottom = box
    dx, dy = (right - left) * padding, (bottom - top) * padding
    return (
        max(0, floor(left - dx)),
        max(0, floor(top - dy)),
        min(size[0], ceil(right + dx)),
        min(size[1], ceil(bottom + dy)),
    )


def crop_animal(
    image: ImageSource, box: Sequence[float], *, padding: float = 0.0
) -> Image.Image | None:
    """Crop an EXIF-oriented RGB image, returning None for an invalid box.

    The box is (left, top, right, bottom) in source pixels with exclusive
    right and bottom edges. Optional ``padding`` expands the clipped box by
    that fraction of its width and height on each side, clamped to the image.
    The crop keeps the source resolution.
    """
    padding = _validate_padding(padding)
    source = prepare_image(image)
    clipped_box = _clip_box(box, source.size)
    if clipped_box is None:
        return None
    if padding > 0.0:
        clipped_box = pad_box(clipped_box, source.size, padding)
    return source.crop(clipped_box)
