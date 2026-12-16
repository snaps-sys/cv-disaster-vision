"""evaluaion merics and their functions"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EvalMetrics:
    loss: float
    accuracy: float
    f1_macro: float
    f1_per_class: list[float]
    confusion_matrix: torch.Tensor  


def compute_confusion_matrix(
    preds: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> torch.Tensor:
    indices = num_classes * labels.long() + preds.long()
    counts = torch.bincount(indices, minlength=num_classes**2)
    return counts.reshape(num_classes, num_classes)


def f1_from_confusion_matrix(cm: torch.Tensor) -> tuple[list[float], float]:
    """Return per-class F1 scores and their macro average."""
    cm = cm.float()
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp  
    fn = cm.sum(dim=1) - tp  

    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    per_class = (
        2 * precision * recall / (precision + recall).clamp_min(1e-12)
    ).tolist()
    macro = sum(per_class) / len(per_class)
    return per_class, macro


@torch.inference_mode()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> EvalMetrics:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        total += labels.size(0)

        outputs = model(images)
        loss = criterion(outputs, labels)

        _, predicted = torch.max(outputs, 1)
        running_loss += loss.item() * labels.size(0)
        running_correct += (predicted == labels).sum().item()
        confusion += compute_confusion_matrix(predicted, labels, num_classes)

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * running_correct / total
    f1_per_class, f1_macro = f1_from_confusion_matrix(confusion)

    return EvalMetrics(
        loss=epoch_loss,
        accuracy=epoch_acc,
        f1_macro=f1_macro,
        f1_per_class=f1_per_class,
        confusion_matrix=confusion.cpu(),
    )