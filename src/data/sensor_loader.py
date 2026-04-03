from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, cast

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _extract_training_config(cfg: Mapping[str, Any]) -> tuple[int, int]:
    training = cfg.get("training", {})
    if not isinstance(training, Mapping):
        raise ValueError("Expected `training` to be a mapping in configs/config.yaml")
    seed = int(training.get("seed", 42))
    batch_size = int(training.get("batch_size", 32))
    return batch_size, seed


@dataclass(frozen=True)
class SensorNormalization:
    """Min-max normalization parameters for 4 sensor columns."""

    min_vals: Tensor  # (4,)
    max_vals: Tensor  # (4,)

    @staticmethod
    def from_data(x: Tensor) -> "SensorNormalization":
        if x.ndim != 2 or x.shape[1] != 4:
            raise ValueError(f"Expected sensor tensor shape (N,4); got {tuple(x.shape)}")
        min_vals = x.min(dim=0).values
        max_vals = x.max(dim=0).values
        return SensorNormalization(min_vals=min_vals, max_vals=max_vals)

    def transform(self, x: Tensor) -> Tensor:
        denom = (self.max_vals - self.min_vals).clamp_min(1e-8)
        return (x - self.min_vals) / denom


class SensorDataset(Dataset[Tensor]):
    """Dataset for flat 4-feature sensor vectors."""

    def __init__(self, x: Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != 4:
            raise ValueError(f"sensor dataset expects (N,4); got {tuple(x.shape)}")
        self.x = x

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> Tensor:
        return self.x[idx]


def get_sensor_dataloader(
    *,
    sensor_path: str | Path = "data/processed/sensor_data.csv",
    config_path: str | Path = "configs/config.yaml",
    num_workers: int = 0,
    pin_memory: bool | None = None,
    shuffle: bool = True,
) -> DataLoader[Tensor]:
    """Create a DataLoader of shape (batch, 4) for sensor vectors."""

    cfg = _read_yaml(config_path)
    batch_size, seed = _extract_training_config(cfg)

    df = pd.read_csv(sensor_path)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "__index"}).set_index("__index")
        df = df.sort_index()

    required_cols = ["voltage_oc", "current_sc", "power_output", "humidity_sensor"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"sensor_data.csv missing required columns: {sorted(missing)}")

    x = torch.from_numpy(df[required_cols].astype("float32").to_numpy())
    norm = SensorNormalization.from_data(x)
    x_norm = norm.transform(x)

    dataset = SensorDataset(x_norm)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader: DataLoader[Tensor] = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
    )
    return loader

