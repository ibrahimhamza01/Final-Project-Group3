"""Standalone detection and cropping for wildlife photographs."""

from .crops import box_area_ratio, box_iou, crop_animal, prepare_image
from .megadetector import Detection, MegaDetector

__all__ = ["Detection", "MegaDetector", "box_area_ratio", "box_iou", "crop_animal", "prepare_image"]
