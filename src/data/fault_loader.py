from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Tuple, cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, random_split


CLASS_NAMES = [
    "Clean",
    "Dusty",
    "Bird-Drop",
    "Snow-Covered",
    "Physical-Damage",
    "Electrical-Damage",
]

CLASS_TO_LABEL: dict[str, int] = {
    "Clean": 0,
    "Dusty": 1,
    "Bird-Drop": 2,
    "Snow-Covered": 3,
    "Physical-Damage": 4,
    "Electrical-Damage": 5,
}


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _extract_training_config(cfg: Mapping[str, Any]) -> tuple[float, int, int]:
    training = cfg.get("training", {})
    if not isinstance(training, Mapping):
        raise ValueError("Expected `training` to be a mapping in configs/config.yaml")

    val_split = float(training.get("val_split", 0.2))
    seed = int(training.get("seed", 42))
    batch_size = int(training.get("batch_size", 32))

    if not (0.0 < val_split < 1.0):
        raise ValueError(f"`training.val_split` must be in (0,1); got {val_split}")
    if batch_size <= 0:
        raise ValueError(f"`training.batch_size` must be > 0; got {batch_size}")

    return val_split, seed, batch_size


def _default_image_transform(image_size: tuple[int, int] = (224, 224)) -> Callable[[Path], Tensor]:
    """Load an RGB image and return an ImageNet-normalized tensor for EfficientNet."""

    from PIL import Image
    import numpy as np

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    width, height = image_size

    def transform(path: Path) -> Tensor:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im = im.resize((width, height), resample=Image.BILINEAR)

            arr = np.asarray(im, dtype="float32")
            x = torch.from_numpy(arr).permute(2, 0, 1)
            x = x / 255.0
            x = (x - mean) / std
            return x

    return transform


@dataclass(frozen=True)
class FaultSample:
    path: Path
    label: int


class FaultDataset(Dataset[Tuple[Tensor, Tensor]]):
    """PV fault-image dataset for learning physically meaningful fault classes."""

    def __init__(
        self,
        samples: Sequence[FaultSample],
        transform: Callable[[Path], Tensor] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.samples))

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        sample = self.samples[idx]
        x = self.transform(sample.path) if self.transform is not None else torch.tensor(0.0)
        y = torch.tensor(sample.label, dtype=torch.long)
        return x, y


def _gather_image_paths(root: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            paths.append(p)
    return sorted(paths)


def get_fault_dataloaders(
    *,
    config_path: str | Path = "configs/config.yaml",
    data_dir: str | Path = "data/raw/solar_faults/",
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
    """Create train/val DataLoaders for 6-class PV fault classification."""

    cfg = _read_yaml(config_path)
    val_split, seed, batch_size = _extract_training_config(cfg)

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Fault data directory does not exist: {root.as_posix()}")

    samples: list[FaultSample] = []
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory does not exist: {class_dir.as_posix()}")

        class_paths = _gather_image_paths(class_dir)
        if len(class_paths) == 0:
            raise FileNotFoundError(f"No images found in class directory: {class_dir.as_posix()}")

        label = CLASS_TO_LABEL[class_name]
        samples.extend(FaultSample(path=p, label=label) for p in class_paths)

    ds = FaultDataset(samples=samples, transform=_default_image_transform(image_size=(224, 224)))

    n_total = len(ds)
    n_val = int(n_total * val_split)
    n_val = max(1, min(n_val, n_total - 1))
    n_train = n_total - n_val

    g = torch.Generator()
    g.manual_seed(seed)
    train_subset, val_subset = cast(
        tuple[Subset[Tuple[Tensor, Tensor]], Subset[Tuple[Tensor, Tensor]]],
        random_split(ds, [n_train, n_val], generator=g),
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader: DataLoader[Tuple[Tensor, Tensor]] = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader: DataLoader[Tuple[Tensor, Tensor]] = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader
