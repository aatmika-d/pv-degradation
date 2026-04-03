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

    sensor_embed_dim = int(model_cfg.get("sensor_embed_dim", 64))
    dropout_p = float(model_cfg.get("dropout", 0.0))
    return sensor_embed_dim, dropout_p


class SensorEncoder(nn.Module):
    """Encode simulated sensor readings into an embedding vector.

    Physical motivation: sensor outputs (voltage/current/power/humidity)
    reflect the combined effects of degradation physics. This MLP compresses
    the flat sensor state into a compact representation used by the fusion
    layer for degradation prediction.
    """

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        super().__init__()

        sensor_embed_dim, dropout_p = _get_model_config(config_path)

        # Input features: (voltage_oc, current_sc, power_output, humidity_sensor) -> 4
        # 3-layer MLP: (4 -> hidden -> hidden -> embed)
        hidden_1 = max(128, sensor_embed_dim * 2)
        hidden_2 = max(64, sensor_embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(4, hidden_1),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_2, sensor_embed_dim),
        )

        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: Tensor) -> Tensor:
        """Encode a tensor shaped (batch, 4)."""

        embedding = self.mlp(x)
        return self.dropout(embedding)

