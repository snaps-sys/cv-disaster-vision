"""evaluaion merics and their functions"""

from dataclasses import dataclass
import torch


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
