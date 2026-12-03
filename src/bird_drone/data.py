from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset
from torchvision import datasets, transforms


IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def split_directory(data_dir: str | Path, split: str) -> Path:
    root = Path(data_dir)
    candidates = ("valid", "val") if split in {"valid", "val"} else (split,)
    for candidate in candidates:
        path = root / candidate
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Could not find the '{split}' split under {root}. Expected folders: {', '.join(candidates)}"
    )


def image_transforms(training: bool, image_size: int = IMAGE_SIZE):
    if training:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.78, 1.0), ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def make_dataset(data_dir: str | Path, split: str, training: bool = False) -> Dataset:
    folder = split_directory(data_dir, split)
    dataset = datasets.ImageFolder(folder, transform=image_transforms(training))
    normalized = {name.casefold() for name in dataset.classes}
    if normalized != {"bird", "drone"}:
        raise ValueError(
            f"Expected exactly 'bird' and 'drone' class folders in {folder}; found {dataset.classes}"
        )
    return dataset


def validate_splits(data_dir: str | Path, splits: tuple[str, ...] = ("train", "valid", "test")) -> list[str]:
    reference: list[str] | None = None
    for split in splits:
        dataset = make_dataset(data_dir, split, training=(split == "train"))
        class_names = [name.casefold() for name in dataset.classes]
        if reference is None:
            reference = class_names
        elif class_names != reference:
            raise ValueError(
                f"Class ordering differs in '{split}': {dataset.classes}. All splits must use the same two class folders."
            )
        if not dataset:
            raise ValueError(f"The '{split}' split contains no readable image files.")
    return reference or []
