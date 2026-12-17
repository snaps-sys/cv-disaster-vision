from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

CLASSES = ("collapsed_structure", "fires", "flood", "normal")


@pytest.fixture
def make_dataset(tmp_path: Path) -> Callable[..., Path]:
    """Create a dummy dataset ."""

    def _make(images_per_class: int = 4) -> Path:
        for split in ("train", "test"):
            for cls in CLASSES:
                for i in range(images_per_class):
                    image_path = tmp_path / split / cls / f"{cls}_{i}.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (32, 32), color=(120, 120, 120)).save(image_path)
        return tmp_path

    return _make
