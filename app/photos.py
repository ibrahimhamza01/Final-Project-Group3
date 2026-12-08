"""Optional photo retention for the observation history (issue #19).

When the user allows it, a sanitized copy of an identified photo is saved under the
configured, Git-ignored photo directory (``outputs/app/photos`` by default). The file
name is stored as the observation's ``image_ref``. Only names written by this module
are ever read back, so an ``image_ref`` cannot point outside the photo directory.
"""

import base64
import io
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

MAX_SIDE = 1280
THUMB_SIDE = 96
_REF = re.compile(r"(?:[0-9a-f]{32}\.jpg|[0-9a-f]{64}\.(?:jpg|png))")


def save_photo(photo_dir, fingerprint: str, image: Image.Image, *, lossless=False) -> str:
    """Store sanitized oriented pixels. Discovery recovery needs the full pixel grid."""
    extension = "png" if lossless else "jpg"
    ref = f"{fingerprint}.{extension}"
    if len(fingerprint) != 64 or not _REF.fullmatch(ref):
        raise ValueError("fingerprint must be a hexadecimal SHA-256 digest")
    path = Path(photo_dir) / ref
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        copy = image.convert("RGB")
        copy.info.clear()
        if not lossless:
            copy.thumbnail((MAX_SIDE, MAX_SIDE))
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / ref
            if lossless:
                copy.save(temporary, format="PNG")
            else:
                copy.save(temporary, format="JPEG", quality=85)
            temporary.replace(path)
    return ref


def photo_path(photo_dir, image_ref):
    """The saved photo for an image_ref, or None if it is missing or not ours."""
    if not isinstance(image_ref, str) or not _REF.fullmatch(image_ref):
        return None
    path = Path(photo_dir) / image_ref
    return path if path.is_file() else None


def load_retained_photo(photo_dir, capture):
    """Verify the locally retained capture against the pixels used for inference."""
    from app.render import ImageLoadError, load_image
    from wildquest.observations import ObservationError

    path = photo_path(photo_dir, capture["image_ref"])
    if not path:
        raise ObservationError("The original capture is unavailable.")
    try:
        image = load_image(path.read_bytes())
    except (ImageLoadError, OSError) as exc:
        raise ObservationError("The original capture could not be opened.") from exc
    if (image.size != (capture["width"], capture["height"])
            or sha256(image.tobytes()).hexdigest() != capture["pixel_digest"]):
        raise ObservationError("The retained photo differs from the original capture.")
    return image


def load_review_photo(photo_dir, capture):
    """Require verified pixels and usable box geometry for an observation review."""
    from wildquest.detection.crops import is_valid_pixel_box
    from wildquest.observations import ObservationError

    if capture is None:
        raise ObservationError("This observation has no saved localized evidence.")
    image = load_retained_photo(photo_dir, capture)
    try:
        boxes = [tuple(json.loads(capture[key])) for key in ("box", "crop_box")]
    except (TypeError, ValueError) as exc:
        raise ObservationError("This observation has no usable saved animal box.") from exc
    if not all(is_valid_pixel_box(box, image.size) for box in boxes):
        raise ObservationError("This observation has no usable saved animal box.")
    return image


def thumbnail_data_uri(photo_dir, image_ref, side=THUMB_SIDE):
    """A small inline JPEG (data URI) for tables, or None when no photo was kept."""
    path = photo_path(photo_dir, image_ref)
    if path is None:
        return None
    try:
        with Image.open(path) as image:
            thumb = image.convert("RGB")
            thumb.thumbnail((side, side))
            buffer = io.BytesIO()
            thumb.save(buffer, format="JPEG", quality=80)
    except OSError:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_location(latitude, longitude):
    """Validate optional, user-supplied coordinates. Returns (lat, lon) or (None, None)."""
    if latitude is None and longitude is None:
        return None, None
    if latitude is None or longitude is None:
        raise ValueError("Enter both latitude and longitude, or leave both empty.")
    latitude, longitude = float(latitude), float(longitude)
    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    return latitude, longitude
