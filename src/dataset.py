"""
dataset.py — PyTorch Dataset + DataLoaders for the crop disease classification task.

Dataset folder layout:
    dataset/
        {Crop}/
            Train/
                {Disease}/
                    *.JPG
            Val/
                {Disease}/
                    *.JPG
            Test/
                {Disease}/
                    *.JPG
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import (
    DATASET_DIR, CLASS_NAMES, IMAGE_SIZE,
    BATCH_SIZE, NUM_WORKERS, PIN_MEMORY,
    IMAGENET_MEAN, IMAGENET_STD,
)


# ─── Label mapping ───────────────────────────────────────────────────────────
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for name, idx in CLASS_TO_IDX.items()}


# ─── Transforms ──────────────────────────────────────────────────────────────
def get_transforms(split: str) -> transforms.Compose:
    """
    Returns augmentation pipeline for each split.
    Train gets heavier augmentation; Val/Test get only resize + normalize.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if split == "Train":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.1)),
        ])
    else:
        # Val and Test — deterministic
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            normalize,
        ])


# ─── Dataset class ────────────────────────────────────────────────────────────
class CropDiseaseDataset(Dataset):
    """
    Walks dataset/{Crop}/{split}/{Disease}/ and builds a flat list of
    (image_path, label_index) pairs.
    """

    def __init__(self, split: str):
        assert split in ("Train", "Val", "Test"), f"Invalid split: {split}"
        self.split     = split
        self.transform = get_transforms(split)
        self.samples: List[Tuple[Path, int]] = []

        self._build_index()

    def _build_index(self):
        base = Path(DATASET_DIR)
        missing_classes = []

        for crop_dir in sorted(base.iterdir()):
            if not crop_dir.is_dir():
                continue
            split_dir = crop_dir / self.split
            if not split_dir.exists():
                continue

            for disease_dir in sorted(split_dir.iterdir()):
                if not disease_dir.is_dir():
                    continue

                label_str = f"{crop_dir.name}___{disease_dir.name}"
                # Strip trailing/leading whitespace from folder names
                label_str = "___".join(p.strip() for p in label_str.split("___"))

                if label_str not in CLASS_TO_IDX:
                    missing_classes.append(label_str)
                    continue

                label_idx = CLASS_TO_IDX[label_str]
                for img_path in disease_dir.iterdir():
                    if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                        self.samples.append((img_path, label_idx))

        if missing_classes:
            print(f"[WARN] These folder names had no matching class label:")
            for m in missing_classes:
                print(f"  - {m!r}")

        print(f"[{self.split}] {len(self.samples):,} images across {len(set(s[1] for s in self.samples))} classes loaded.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, label


# ─── DataLoader factory ───────────────────────────────────────────────────────
def get_dataloaders() -> Dict[str, DataLoader]:
    """
    Returns a dict of DataLoaders for Train, Val, and Test splits.
    """
    loaders = {}
    for split in ("Train", "Val", "Test"):
        dataset = CropDiseaseDataset(split)
        shuffle = (split == "Train")
        loaders[split] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            drop_last=(split == "Train"),
        )
    return loaders


# ─── Quick sanity check ───────────────────────────────────────────────────────
if __name__ == "__main__":
    loaders = get_dataloaders()
    for split, loader in loaders.items():
        images, labels = next(iter(loader))
        print(f"{split}: batch shape={images.shape}, labels={labels[:4].tolist()}")
