"""Manifest-backed image loading; test splits are intentionally inaccessible."""

import csv
import json
import random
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


class WildlifeDataset(Dataset):
    """Read exact class IDs and local image paths from the frozen manifest."""

    def __init__(
        self,
        repo_root,
        split,
        transform=None,
        manifest_path=None,
        mapping_path=None,
        crop_manifest_path=None,
        crop_prob=0.5,
        crop_seed=42,
    ):
        if split not in ALLOWED_SPLITS:
            raise ValueError("Only train/val are permitted; test sets are held out")
        if not 0.0 <= crop_prob <= 1.0:
            raise ValueError("crop_prob must be between 0 and 1")
        root = Path(repo_root).resolve()
        manifest = Path(manifest_path) if manifest_path else root / "Code/configs/dataset_manifest.csv"
        mapping = Path(mapping_path) if mapping_path else root / "Code/configs/class_mapping.json"
        self.repo_root = root
        self.split = split
        self._uses_default_transform = transform is None
        self.transform = transform if transform is not None else image_transforms(split)
        self.crop_prob = float(crop_prob)
        self._crop_rng = random.Random(crop_seed)
        self._crop_paths: dict[Path, Path] = {}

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
        if crop_manifest_path is not None and split == "train":
            crop_csv = Path(crop_manifest_path)
            with crop_csv.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    crop_file = Path(row["crop_path"])
                    if not crop_file.is_absolute():
                        crop_file = root / crop_file
                    if crop_file.is_file():
                        self._crop_paths[root / row["local_path"]] = crop_file

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        crop_path = self._crop_paths.get(image_path)
        if crop_path is not None and self._crop_rng.random() < self.crop_prob:
            image_path = crop_path
        with Image.open(image_path) as image:
            # PIL copies an already-RGB frame on convert. The built-in transforms
            # consume it while the file is open. Keep custom transforms' owned copy.
            if image.mode != "RGB" or not self._uses_default_transform:
                image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, label


def make_dataloaders(repo_root, batch_size=32, num_workers=4, seed=42, *,
                     pin_memory=None, persistent_workers=False,
                     crop_manifest_path=None, crop_prob=0.5):
    """Construct *only* training and validation loaders (never held-out tests)."""
    import torch
    train = WildlifeDataset(
        repo_root, "train",
        crop_manifest_path=crop_manifest_path,
        crop_prob=crop_prob,
        crop_seed=seed,
    )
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
