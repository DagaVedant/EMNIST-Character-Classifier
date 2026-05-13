"""
src/dataset.py
Handles downloading, splitting, and loading EMNIST data.
All transform logic lives here — train.py just calls get_dataloaders().
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from typing import Tuple


# EMNIST Balanced: 47 classes
# Digits 0-9 plus letters where visually ambiguous pairs are merged (e.g. C/c, O/0)
EMNIST_LABELS = (
    list("0123456789") +
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
)

# EMNIST images are transposed relative to normal orientation — we fix that.
def _fix_emnist(img):
    """Rotate + flip to get correct upright orientation."""
    import torchvision.transforms.functional as F
    return F.hflip(F.rotate(img, -90))


def get_transforms(train: bool = True) -> transforms.Compose:
    """
    Returns the transform pipeline for train or test/val splits.
    Training adds mild augmentation to improve generalization.
    """
    base = [
        transforms.Lambda(_fix_emnist),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),   # standard MNIST-family stats
    ]

    if train:
        augmentation = [
            transforms.RandomAffine(
                degrees=10,          # slight rotation
                translate=(0.05, 0.05),
                scale=(0.9, 1.1),
            ),
        ]
        # Insert augmentation before ToTensor
        return transforms.Compose(augmentation + base)

    return transforms.Compose(base)


def get_dataloaders(
    raw_dir: str = "data/raw",
    batch_size: int = 128,
    val_split: float = 0.1,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Downloads EMNIST (once) and returns (train_loader, val_loader, test_loader).

    Args:
        raw_dir:     where to store/look for the raw dataset
        batch_size:  images per batch
        val_split:   fraction of train data held out for validation
        num_workers: parallel workers for data loading

    Returns:
        (train_loader, val_loader, test_loader)
    """
    print("Loading EMNIST Balanced dataset...")

    full_train = datasets.EMNIST(
        root=raw_dir,
        split="balanced",
        train=True,
        download=True,
        transform=get_transforms(train=True),
    )

    test_dataset = datasets.EMNIST(
        root=raw_dir,
        split="balanced",
        train=False,
        download=True,
        transform=get_transforms(train=False),
    )

    # Split training set into train + validation
    n_val   = int(len(full_train) * val_split)
    n_train = len(full_train) - n_val
    train_dataset, val_dataset = random_split(
        full_train,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    # Val/test use test transforms (no augmentation), so we swap the transform
    val_dataset.dataset.transform = get_transforms(train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"  Train samples : {n_train:,}")
    print(f"  Val   samples : {n_val:,}")
    print(f"  Test  samples : {len(test_dataset):,}")
    print(f"  Classes       : {len(EMNIST_LABELS)}")

    return train_loader, val_loader, test_loader
