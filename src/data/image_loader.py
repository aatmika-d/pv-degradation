from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Tuple, cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from elpv_dataset.utils import load_dataset


@dataclass(frozen=True)
class ImageNormalization:
    """Normalize image tensors after scaling to [0, 1].

    Physical motivation: stable input scaling improves optimization and makes model
    behavior comparable across datasets and runs.
    """

    mean: float = 0.5
    std: float = 0.5

    def __call__(self, x: Tensor) -> Tensor:
        if x.dtype != torch.float32:
            x = x.float()
        # Expect x in [0, 1]. If user passes uint8-like float range, handle it.
        if x.max().item() > 1.0:
            x = x / 255.0
        return (x - self.mean) / self.std


class ELPVImageDataset(Dataset[Tuple[Tensor, Tensor]]):
    """ELPV images + labels with an optional transform."""

    def __init__(
        self,
        images: Tensor,
        labels: Tensor,
        transform: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        if images.ndim == 3:
            images = images.unsqueeze(1)  # (N, 1, H, W)
        if images.ndim != 4:
            raise ValueError(f"Expected images with shape (N,H,W) or (N,C,H,W); got {tuple(images.shape)}")
        if labels.ndim == 1:
            labels = labels.unsqueeze(1)
        self._images = images
        self._labels = labels
        self._transform = transform

    def __len__(self) -> int:
        return int(self._images.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        x = self._images[idx]
        y = self._labels[idx]
        if self._transform is not None:
            x = self._transform(x)
        return x, y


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


def _coerce_dataset_output(ds_out: Any) -> tuple[Tensor, Tensor]:
    # Common shapes observed in ELPV loaders:
    # - (images, labels)
    # - (images, labels, meta)
    if isinstance(ds_out, tuple) and len(ds_out) >= 2:
        images, labels = ds_out[0], ds_out[1]
    elif isinstance(ds_out, Mapping) and "images" in ds_out and "labels" in ds_out:
        images, labels = ds_out["images"], ds_out["labels"]
    else:
        raise ValueError("Unsupported output from `load_dataset()`. Expected tuple(images, labels, ...) or mapping.")

    images_t = torch.as_tensor(images)
    labels_t = torch.as_tensor(labels.copy())
    return images_t, labels_t


def get_elpv_dataloaders(
    config_path: str | Path = "configs/config.yaml",
    *,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
    """Create train/val DataLoaders for the ELPV dataset.

    Uses `training.val_split` and `training.seed` from `configs/config.yaml` to create a
    reproducible split, and applies mean/std normalization (0.5, 0.5).
    """

    cfg = _read_yaml(config_path)
    val_split, seed, batch_size = _extract_training_config(cfg)

    images, labels = _coerce_dataset_output(load_dataset())
    ds = ELPVImageDataset(images=images, labels=labels, transform=ImageNormalization(mean=0.5, std=0.5))

    n_total = len(ds)
    n_val = int(n_total * val_split)
    n_val = max(1, min(n_val, n_total - 1))
    n_train = n_total - n_val

    g = torch.Generator()
    g.manual_seed(seed)
    train_subset, val_subset = cast(tuple[Subset[Tuple[Tensor, Tensor]], Subset[Tuple[Tensor, Tensor]]], random_split(ds, [n_train, n_val], generator=g))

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

