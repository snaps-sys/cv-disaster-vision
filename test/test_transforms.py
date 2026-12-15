from PIL import Image

from cv_disaster_vision.config import IMAGENET_MEAN, IMAGENET_STD
from cv_disaster_vision.loader import get_transforms


def test_transforms_produce_fixed_size_tensor():
    image = Image.new("RGB", (64, 48), color=(120, 120, 120))

    for augment in (False, True):
        tensor = get_transforms(IMAGENET_MEAN, IMAGENET_STD, augment=augment)(image)
        assert tensor.shape == (3, 224, 224)
    for augment in (False, True):
        tensor = get_transforms(IMAGENET_MEAN, IMAGENET_STD, augment=augment)(image)
        assert tensor.shape == (3, 224, 224)