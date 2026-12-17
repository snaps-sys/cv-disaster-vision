from collections.abc import Callable
from pathlib import Path

from cv_disaster_vision.config import IMAGENET_MEAN, IMAGENET_STD
from cv_disaster_vision.loader import get_data_loaders


def test_file_loader_args(make_dataset: Callable[..., Path]):
    train_data, validate_data, test_data, classes = get_data_loaders(
        make_dataset(),
        batch_size=2,
        num_workers=0,
        val_split=0.5,
        seed=42,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    assert train_data.batch_size == 2
    assert validate_data.batch_size == 2
    assert test_data.batch_size == 2
    assert classes == ["collapsed_structure", "fires", "flood", "normal"]
    assert (len(train_data.dataset), len(validate_data.dataset)) == (8, 8)
    assert len(test_data.dataset) == 16
