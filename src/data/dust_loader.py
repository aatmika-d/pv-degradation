from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Tuple, cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, random_split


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


def _default_image_transform(image_size: tuple[int, int] = (300, 300)) -> Callable[[Path], Tensor]:
    """Load an image from disk and return a normalized grayscale tensor."""

    # Local import: avoids requiring PIL unless this loader is actually used.
    from PIL import Image
    import numpy as np

    mean = 0.5
    std = 0.5
    width, height = image_size

    def transform(path: Path) -> Tensor:
        with Image.open(path) as im:
            im = im.convert("L")  # 1-channel grayscale
            im = im.resize((width, height), resample=Image.BILINEAR)

            arr = np.asarray(im, dtype="float32")  # (H, W) in [0, 255]
            x = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)
            x = x / 255.0
            x = (x - mean) / std
            return x

    return transform


@dataclass(frozen=True)
class DustSample:
    path: Path
    label: int


class DustDataset(Dataset[Tuple[Tensor, Tensor]]):
    """Dust classification dataset with clean/dusty binary labels."""

    def __init__(
        self,
        samples: Sequence[DustSample],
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


def get_dust_dataloaders(
    *,
    config_path: str | Path = "configs/config.yaml",
    clean_dir: str | Path = "data/raw/dust_detection/clean",
    dusty_dir: str | Path = "data/raw/dust_detection/dusty",
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
    """Create train/val DataLoaders for dust detection images."""

    cfg = _read_yaml(config_path)
    val_split, seed, batch_size = _extract_training_config(cfg)

    clean_root = Path(clean_dir)
    dusty_root = Path(dusty_dir)
    if not clean_root.exists():
        raise FileNotFoundError(f"Clean directory does not exist: {clean_root.as_posix()}")
    if not dusty_root.exists():
        raise FileNotFoundError(f"Dusty directory does not exist: {dusty_root.as_posix()}")

    clean_paths = _gather_image_paths(clean_root)
    dusty_paths = _gather_image_paths(dusty_root)
    if len(clean_paths) == 0:
        raise FileNotFoundError(f"No images found in clean directory: {clean_root.as_posix()}")
    if len(dusty_paths) == 0:
        raise FileNotFoundError(f"No images found in dusty directory: {dusty_root.as_posix()}")

    samples: list[DustSample] = [DustSample(path=p, label=0) for p in clean_paths] + [
        DustSample(path=p, label=1) for p in dusty_paths
    ]

    ds = DustDataset(samples=samples, transform=_default_image_transform(image_size=(300, 300)))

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

