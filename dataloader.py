"""CIFAR-10 data loading utilities."""

from pathlib import Path

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

# Per-channel mean/std for CIFAR-10 (computed over the training set).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_datasets(root="./data", augment=True, download=True):
    """Download (if needed) and build the CIFAR-10 train/test datasets.

    Args:
        root: Directory to store/read the raw data.
        augment: Apply random crop + horizontal flip to the training set.
        download: Download the data if it is not already present.

    Returns:
        (train_dataset, test_dataset)
    """
    root = str(Path(root).expanduser())

    normalize = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)

    train_tf = [T.ToTensor(), normalize]
    if augment:
        train_tf = [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            *train_tf,
        ]

    train_ds = torchvision.datasets.CIFAR10(
        root=root, train=True, download=download, transform=T.Compose(train_tf)
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=root, train=False, download=download,
        transform=T.Compose([T.ToTensor(), normalize]),
    )
    return train_ds, test_ds


def get_cifar10_loaders(
    root="./data",
    batch_size=128,
    num_workers=4,
    augment=True,
    download=True,
):
    """Build train/test DataLoaders for CIFAR-10.

    Returns:
        (train_loader, test_loader)
    """
    train_ds, test_ds = get_cifar10_datasets(
        root=root, augment=augment, download=download
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


if __name__ == "__main__":
    # Trigger the download and print a quick sanity check.
    train_loader, test_loader = get_cifar10_loaders()
    images, labels = next(iter(train_loader))
    print(f"train batches: {len(train_loader)}, test batches: {len(test_loader)}")
    print(f"batch images: {tuple(images.shape)}, labels: {tuple(labels.shape)}")
