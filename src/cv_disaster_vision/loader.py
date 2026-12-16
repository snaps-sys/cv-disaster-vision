from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder


def get_transforms(
    mean: list[float],
    std: list[float],
    augment: bool = True,
) -> transforms.Compose:
    if augment:
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_data_loaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    val_split: float,
    seed: int,
    mean: list[float],
    std: list[float],
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """"load the data in sequence (train, validate, test)"""
    train_set = ImageFolder(
        root=data_dir / "train", transform=get_transforms(mean, std, True)
    )

    validation_set = ImageFolder(
        root=data_dir / "train", transform=get_transforms(mean, std, False)
    )

    test_set = ImageFolder(
        root=data_dir / "test", transform=get_transforms(mean, std, False)
    )

    train_size = int((1.0 - val_split) * len(train_set))
    val_size = len(train_set) - train_size
    train_subset, val_subset = random_split(
        train_set,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    val_subset = Subset(validation_set, val_subset.indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    classes = train_set.classes
    return train_loader, val_loader, test_loader, classes
