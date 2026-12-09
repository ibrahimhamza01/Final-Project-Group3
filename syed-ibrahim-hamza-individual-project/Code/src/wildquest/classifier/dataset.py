"""Manifest-backed image loading; test splits are intentionally inaccessible."""

import csv
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ALLOWED_SPLITS = frozenset(("train", "val"))


def image_transforms(split):
    """Light augmentation for training; pretrained-weight preprocessing for validation."""
    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD, inplace=True),
        ])
    if split == "val":
        return EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()
    raise ValueError("Training may only read the 'train' or 'val' split")


LEGACY_PREPROCESSING = "imagenet_center_crop"
LETTERBOX_PREPROCESSING = "imagenet_letterbox"


def letterbox(image):
    """Bicubic resize to fit 224 square, with neutral ImageNet-mean RGB padding."""
    width, height = image.size
    scale = 224 / max(width, height)
    shape = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(shape, resample=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (224, 224), tuple(round(v * 255) for v in IMAGENET_MEAN))
    canvas.paste(resized, ((224 - shape[0]) // 2, (224 - shape[1]) // 2))
    return canvas


def configured_transform(split, preprocessing):
    if preprocessing == LEGACY_PREPROCESSING:
        return image_transforms(split)
    if preprocessing != LETTERBOX_PREPROCESSING or split not in ALLOWED_SPLITS:
        raise ValueError(f"Unsupported preprocessing {preprocessing!r} for {split}")
    operations = [letterbox]
    if split == "train":
        operations.append(transforms.RandomHorizontalFlip())
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)


class WildlifeDataset(Dataset):
    """Read exact class IDs and local image paths from the frozen manifest."""

    def __init__(self, repo_root, split, transform=None, manifest_path=None, mapping_path=None):
        if split not in ALLOWED_SPLITS:
            raise ValueError("Only train/val are permitted; test sets are held out")
        root = Path(repo_root).resolve()
        manifest = Path(manifest_path) if manifest_path else root / "Code/configs/dataset_manifest.csv"
        mapping = Path(mapping_path) if mapping_path else root / "Code/configs/class_mapping.json"
        self.repo_root = root
        self.split = split
        self._uses_default_transform = transform is None
        self.transform = transform if transform is not None else image_transforms(split)

        labels = json.loads(mapping.read_text(encoding="utf-8"))["id_to_label"]
        if set(labels) != {str(i) for i in range(25)}:
            raise ValueError("Expected the existing 25-class mapping")
        self.id_to_label = labels
        self.samples = []
        with manifest.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {"class_id", "split", "local_path", "scientific_name"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("Manifest lacks required columns")
            for row in reader:
                if row["split"] != split:
                    continue
                class_id = int(row["class_id"])
                if class_id not in range(25) or row["scientific_name"] != labels[str(class_id)]:
                    raise ValueError("Manifest/class mapping mismatch")
                relative = Path(row["local_path"])
                if (relative.is_absolute() or ".." in relative.parts
                        or relative.parent != Path("data/raw/images") / split / f"{class_id:02d}"):
                    raise ValueError(f"Unsafe or unexpected image path: {relative}")
                self.samples.append((root / relative, class_id))
        if not self.samples:
            raise ValueError(f"No {split} rows found in {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            # PIL copies an already-RGB frame on convert. The built-in transforms
            # consume it while the file is open. Keep custom transforms' owned copy.
            if image.mode != "RGB" or not self._uses_default_transform:
                image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, label


def make_dataloaders(repo_root, batch_size=32, num_workers=4, seed=42, *,
                     pin_memory=None, persistent_workers=False):
    """Construct *only* training and validation loaders (never held-out tests)."""
    import torch
    train = WildlifeDataset(repo_root, "train")
    val = WildlifeDataset(repo_root, "val")
    generator = torch.Generator().manual_seed(seed)
    # Persistence is opt-in: surviving workers carry their augmentation RNG into the next epoch.
    options = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        generator=generator,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    return train_loader, val_loader
