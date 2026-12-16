import sys
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from cv_disaster_vision.config import IMAGENET_MEAN, IMAGENET_STD, TrainingConfig
from cv_disaster_vision.loader import get_data_loaders, get_transforms
from cv_disaster_vision.train import build_model, validate


@torch.inference_mode()
def classify_image(
    model: nn.Module,
    image_path: str,
    classes: list[str],
    device: torch.device = torch.device("cpu"),
) -> tuple[str, float]:
    transform = get_transforms(IMAGENET_MEAN, IMAGENET_STD, False)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device, non_blocking=True)
    model.eval()
    outputs = model(tensor)
    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)
    return classes[predicted.item()], confidence.item()


def main() -> None:
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/best_model.pt"
    config = TrainingConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    _, _, test_loader, classes = get_data_loaders(
        Path(config.data_dir),
        config.batch_size,
        config.num_workers,
        config.val_split,
        config.seed,
        IMAGENET_MEAN,
        IMAGENET_STD,
    )

    model = build_model(len(classes), config.model_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = validate(model, test_loader, nn.CrossEntropyLoss(), device, len(classes))
    print(f"Accuracy={metrics.accuracy:.2f}% ")
    print(f"macro_f1={metrics.f1_macro:.4f} ")
    for name, f1 in zip(classes, metrics.f1_per_class):
        print(f"F1 {name}: {f1:.4f}")
    print(metrics.confusion_matrix)


if __name__ == "__main__":
    main()
