from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, cast

import torch
from torch import Tensor
import torch.nn as nn


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _get_model_config(config_path: str | Path) -> tuple[int, float]:
    cfg = _read_yaml(config_path)
    model_cfg = cfg.get("model", {})
    if not isinstance(model_cfg, Mapping):
        raise ValueError("Expected `model` to be a mapping in configs/config.yaml")

    weather_embed_dim = int(model_cfg.get("weather_embed_dim", 128))
    dropout_p = float(model_cfg.get("dropout", 0.0))
    return weather_embed_dim, dropout_p


class WeatherEncoder(nn.Module):
    """Encode weather/physics time-series into an embedding vector.

    Physical motivation: temporal variations in module-relevant physics signals
    (temperature, cumulative UV dose, and module relative humidity) strongly
    influence degradation dynamics. This LSTM summarizes the time-series into a
    compact embedding for downstream temporal regression and uncertainty modeling.
    """

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        super().__init__()

        weather_embed_dim, dropout_p = _get_model_config(config_path)

        # Input features: (temp_module, uv_dose, rh_module) -> 3 channels
        self.lstm = nn.LSTM(
            input_size=3,
            hidden_size=weather_embed_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout_p,
        )

        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: Tensor) -> Tensor:
        """Encode a tensor shaped (batch, sequence_length, 3)."""

        # LSTM returns:
        # - output: (batch, sequence_length, hidden_size)
        # - h_n: (num_layers, batch, hidden_size)
        _, (h_n, _) = self.lstm(x)
        embedding = h_n[-1]  # last layer's hidden state: (batch, hidden_size)
        return self.dropout(embedding)

