import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import models

from cv_disaster_vision.config import (
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    WEIGHTS_PATH,
    TrainingConfig,
)
from cv_disaster_vision.loader import get_data_loaders
from cv_disaster_vision.validate import EvalMetrics, validate


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return True
        if score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False
        self.best_score = score
        self.counter = 0
        return True


class CheckpointSaver:
    def __init__(self, save_dir: str, max_to_keep: int = 3) -> None:
        self.save_dir = Path(save_dir)
        self.max_to_keep = max_to_keep
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: optim.lr_scheduler.LRScheduler,
        epoch: int,
        val_f1: float,
        is_best: bool = False,
    ) -> None:
        raw_model = getattr(model, "_orig_mod", model)
        state = {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_f1": val_f1,
        }
        epoch_path = self.save_dir / f"epoch_{epoch:03d}_f1_{val_f1:.4f}.pt"
        torch.save(state, epoch_path)

        if is_best:
            torch.save(state, self.save_dir / "best_model.pt")

        checkpoints = sorted(
            self.save_dir.glob("epoch_*_f1_*.pt"),
            key=lambda p: float(p.stem.split("_f1_")[1]),
            reverse=True,
        )
        for ckpt in checkpoints[self.max_to_keep :]:
            ckpt.unlink(missing_ok=True)

    def load_best(
        self, model: nn.Module, optimizer: optim.Optimizer | None = None
    ) -> int:
        best_path = self.save_dir / "best_model.pt"
        if not best_path.exists():
            return 0
        state = torch.load(best_path, weights_only=True, map_location="cpu")
        getattr(model, "_orig_mod", model).load_state_dict(state["model_state_dict"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        return state["epoch"]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    clip_max_norm: float = 1.0,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        total += labels.size(0)
        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            optimizer.step()

        _, predicted = torch.max(outputs, 1)
        running_loss += loss.item() * labels.size(0)
        running_correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * running_correct / total
    return epoch_loss, epoch_acc


def build_model(num_classes: int, model_name: str) -> nn.Module:
    if model_name != "mobilenet_v3_large":
        raise ValueError(f"unknown model: {model_name}")
    weights = models.MobileNet_V3_Large_Weights.DEFAULT
    model = models.mobilenet_v3_large(weights=weights)
    last_layer = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last_layer.in_features, num_classes)
    return model

def load_the_normalization_weights(path):
    weight_map = {}
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            weight_map[row["class"]] = float(row["weight"])

    ordered_weights = [weight_map[c] for c in CLASSES]
    return ordered_weights

@dataclass
class TrainingResult:
    best_epoch: int
    best_val: EvalMetrics
    best_checkpoint: Path


def train(config: TrainingConfig) -> TrainingResult:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"running on: {device}"
        + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
    )

    train_loader, val_loader, _test_loader, classes = get_data_loaders(
        Path(config.data_dir),
        config.batch_size,
        config.num_workers,
        config.val_split,
        config.seed,
        IMAGENET_MEAN,
        IMAGENET_STD,
    )

    model = build_model(len(classes), config.model_name).to(device)
    class_weights = torch.tensor(load_the_normalization_weights(WEIGHTS_PATH), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    start_epoch = 1
    if config.resume:
        checkpoint = torch.load(config.resume, weights_only=True, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1

    if config.compile_model:
        model = torch.compile(model)

    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")
    saver = CheckpointSaver(config.save_dir, config.max_keep_checkpoints)
    stopper = EarlyStopping(config.patience)

    best_val: EvalMetrics | None = None
    best_epoch = 0

    for epoch in range(start_epoch, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion, 
            optimizer, 
            scaler, 
            device
        )
        val = validate(model, val_loader, criterion, device, len(classes))

        is_best = stopper.step(val.f1_macro)
        scheduler.step()
        saver.save(model, optimizer, scheduler, epoch, val.f1_macro, is_best)
        if is_best:
            best_val, best_epoch = val, epoch

        print(
            f"Epoch {epoch:03d}/{config.epochs:03d} "
            f"Train_Loss={train_loss:.4f} train_acc={train_acc:.2f}% "
            f"Val_Loss={val.loss:.4f} val_acc={val.accuracy:.2f}% "
            f"Val_F1={val.f1_macro:.4f}"
            f"{'  <- Best' if is_best else ''}"
        )
        if stopper.early_stop:
            print(f"early stopping after {epoch} epochs")
            break

    return TrainingResult(
        best_epoch=best_epoch,
        best_val=best_val,
        best_checkpoint=saver.save_dir / "best_model.pt",
    )


def main() -> None:
    config = TrainingConfig()
    result = train(config)
    print(
        f"Best Epoch {result.best_epoch}: "
        f"F1={result.best_val.f1_macro:.4f}, "
        f"Acc={result.best_val.accuracy:.2f}%"
    )


if __name__ == "__main__":
    main()
