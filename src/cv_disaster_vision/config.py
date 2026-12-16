import pathlib
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[2]
WEIGHTS_PATH = ROOT / "data" / "photos_weights.csv"
DATA_PATH= ROOT/  "data" / "splits"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASSES = ["disaster", "non-disaster"]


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
    save_dir: str = "checkpoints"
    resume: str | None = None
    model_name: str = "mobilenet_v3_large"


@dataclass
class InferenceConfig:
    model_path: str = "checkpoints/best_model.pt"
    image_path: str = ""
    classes: list[str] = field(default_factory=lambda: list(CLASSES))
    batch_size: int = 32
    compile_model: bool = True
    model_name: str = "mobilenet_v3_large"
