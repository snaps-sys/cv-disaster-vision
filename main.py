import sys

import torch

from cv_disaster_vision.config import InferenceConfig
from cv_disaster_vision.evaluation import classify_image
from cv_disaster_vision.train import build_model


def main():
    if len(sys.argv) < 2:
        raise SystemExit("use: uv run main.py \"<image_path>\" ")

    config = InferenceConfig()
    config.image_path = sys.argv[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(config.classes), config.model_name).to(device)
    if config.compile_model:
        model = torch.compile(model)
    checkpoint = torch.load(config.model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    label, confidence = classify_image(model, config.image_path, config.classes, device)
    print(f"{label}: {confidence:.2%}")


if __name__ == "__main__":
    main()
