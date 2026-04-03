from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, cast

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

TRAIN_SEQUENCE_LENGTH = 24


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _extract_training_config(cfg: Mapping[str, Any]) -> tuple[float, int]:
    training = cfg.get("training", {})
    if not isinstance(training, Mapping):
        raise ValueError("Expected `training` to be a mapping in configs/config.yaml")
    seed = int(training.get("seed", 42))
    batch_size = int(training.get("batch_size", 32))
    return batch_size, seed


@dataclass(frozen=True)
class WeatherWindowConfig:
    sequence_length: int = TRAIN_SEQUENCE_LENGTH
    features: tuple[str, str, str] = ("temp_module", "uv_dose", "rh_module")


class WeatherWindowDataset(Dataset[Tensor]):
    """Dataset of sliding windows over (temp_module, uv_dose, rh_module)."""

    def __init__(self, weather_features: Tensor, *, sequence_length: int) -> None:
        """
        Args:
          weather_features: (N, 3) tensor in chronological order.
        """
        if weather_features.ndim != 2 or weather_features.shape[1] != 3:
            raise ValueError(f"weather_features must have shape (N, 3); got {tuple(weather_features.shape)}")
        if len(weather_features) < sequence_length:
            raise ValueError(
                f"Not enough rows ({len(weather_features)}) for sequence_length={sequence_length}."
            )

        self.weather_features = weather_features
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        # Last window starts at N - sequence_length
        return int(len(self.weather_features) - self.sequence_length + 1)

    def __getitem__(self, idx: int) -> Tensor:
        # Returns (sequence_length, 3)
        window = self.weather_features[idx : idx + self.sequence_length]
        return window


def get_weather_dataloader(
    *,
    features_path: str | Path = "data/processed/pvdeg_features.csv",
    config_path: str | Path = "configs/config.yaml",
    num_workers: int = 0,
    pin_memory: bool | None = None,
    shuffle: bool = True,
    sequence_length: int = TRAIN_SEQUENCE_LENGTH,
) -> DataLoader[Tensor]:
    """Create a DataLoader of shape (batch, 24, 3) for weather physics windows."""

    cfg = _read_yaml(config_path)
    batch_size, seed = _extract_training_config(cfg)

    df = pd.read_csv(features_path)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "__index"}).set_index("__index")
        df = df.sort_index()

    required_cols = ["temp_module", "uv_dose", "rh_module"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"pvdeg_features.csv missing required columns: {sorted(missing)}")

    features_df = df[required_cols].astype("float32")
    weather_features = torch.from_numpy(features_df.to_numpy())

    dataset = WeatherWindowDataset(weather_features, sequence_length=sequence_length)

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

