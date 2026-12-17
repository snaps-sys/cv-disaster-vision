import argparse
import csv
import time

import torch
from torch import nn

from cv_disaster_vision.config import ROOT, InferenceConfig
from cv_disaster_vision.train import build_model

def benchmark(fn, x, warmup, runs, device):
    with torch.inference_mode():
        for _ in range(warmup):
            _ = fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            out = fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        time_ms = (time.perf_counter() - start) * 1000.0 / runs
    return out, time_ms

def profile_cuts(model: nn.Module, output_csv: str = "cuts.csv", runs: int = 100, warmup: int = 10):
    device = next(model.parameters()).device
    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    num_layers = len(model.features)

    rows = []
    for k in range(num_layers + 1):  
        part_first = model.features[:k]
        part_second = nn.Sequential(
            model.features[k:],
            model.avgpool,
            nn.Flatten(1),
            model.classifier,
        )

        out_image, t_first_ms = benchmark(part_first, dummy, warmup, runs, device)
        _, t_second_ms = benchmark(part_second, out_image, warmup, runs, device)

        d_bytes = out_image.numel() * out_image.element_size()
        rows.append({
            "k": k,
            "t_first_ms": round(t_first_ms, 4),
            "t_second_ms": round(t_second_ms, 4),
            "t_total_ms": round(t_first_ms + t_second_ms, 4),
            "d_bytes": d_bytes,
        })

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "t_first_ms", "t_second_ms", "t_total_ms", "d_bytes"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} cut points to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile every cut point of the model")
    parser.add_argument("--output", default=str(ROOT / "cuts.csv"))
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    config = InferenceConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(len(config.classes), config.model_name).to(device)

    checkpoint_path = ROOT / config.model_path
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"loaded weights from {checkpoint_path}")
    else:
        print(f"no checkpoint at {checkpoint_path}, using pretrained weights "
              f"(timing does not depend on weights)")

    # We dont use torch.compile here, because it hides the model.features 
    profile_cuts(model, output_csv=args.output, runs=args.runs, warmup=args.warmup)


if __name__ == "__main__":
    main()