import pathlib
from dataclasses import dataclass, field

DATA_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "splits"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASSES = ["collapsed_structure", "fires", "flood", "normal"]


@dataclass
class TrainingConfig:
    data_dir: str = str(DATA_PATH)
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    seed: int = 42
    num_workers: int = 4
    val_split: float = 0.15
    patience: int = 10
    max_keep_checkpoints: int = 3
    compile_model: bool = False
    amp: bool = True
    log_dir: str = "runs/disaster"
    save_dir: str = "checkpoints"
    resume: str | None = None
    model_name: str = "mobilenet_v3_large"


@dataclass
class InferenceConfig:
    model_path: str = "best_model.pth"
    image_path: str = ""
    classes: list[str] = field(default_factory=lambda: list(CLASSES))
    batch_size: int = 32
    compile_model: bool = True
