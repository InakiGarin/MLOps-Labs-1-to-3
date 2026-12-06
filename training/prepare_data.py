
"""Download and prepare the Oxford-IIIT Pet dataset."""

from pathlib import Path

import torch
from torch.utils.data import random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet


DATA_DIR = Path("data/oxford-iiit-pet")
SEED = 42
IMAGE_SIZE = 224


def get_transforms():
    """Define image transformations for MobileNetV2."""

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ]
    )


def download_dataset():
    """Download and split the Oxford-IIIT Pet dataset."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    image_transforms = get_transforms()

    trainval_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=image_transforms,
        download=True,
    )

    test_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="test",
        target_types="category",
        transform=image_transforms,
        download=True,
    )

    train_size = int(0.8 * len(trainval_dataset))
    val_size = len(trainval_dataset) - train_size

    train_dataset, val_dataset = random_split(
        trainval_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )

    print(f"Train images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Test images: {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":
    train_dataset, val_dataset, test_dataset = download_dataset()

    image, label = train_dataset[0]

    print(f"Image shape: {image.shape}")
    print(f"Image min: {image.min():.4f}")
    print(f"Image max: {image.max():.4f}")
    print(f"Label: {label}")
