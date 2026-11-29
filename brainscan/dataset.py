"""PyTorch Dataset: turns rows of the split table into (image_tensor, label) pairs.

Augmentation (random flips/rotations/brightness) is applied to training images
only. It shows the model slightly different versions of each scan every epoch,
which fights overfitting -- important with only a few thousand images.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from brainscan import config


def build_transforms(train: bool) -> transforms.Compose:
    resize = [transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE))]
    augment = [
        transforms.RandomHorizontalFlip(),             # brains are ~symmetric
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ] if train else []
    to_tensor = [
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]
    return transforms.Compose(resize + augment + to_tensor)


class BrainScanDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        root: Path = config.RAW_DATA_DIR,
        train: bool = False,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.root = root
        self.transform = build_transforms(train)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        # MRI slices are often grayscale; convert to 3 channels because the
        # pretrained network expects RGB input.
        with Image.open(self.root / row["path"]) as img:
            image = self.transform(img.convert("RGB"))
        return image, torch.tensor(row["label"], dtype=torch.float32)
