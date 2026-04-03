from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, cast

import torch
from torch import Tensor
import torch.nn as nn

from src.models.fusion import FusionModule
from src.models.image_encoder import ImageEncoder
from src.models.sensor_encoder import SensorEncoder
from src.models.weather_encoder import WeatherEncoder


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _get_model_cfg(config_path: str | Path) -> tuple[int, int, float]:
    cfg = _read_yaml(config_path)
    model_cfg = cfg.get("model", {})
    if not isinstance(model_cfg, Mapping):
        raise ValueError("Expected `model` to be a mapping in configs/config.yaml")

    prediction_horizon_years = int(model_cfg["prediction_horizon_years"])
    fusion_dim = int(model_cfg["fusion_dim"])
    dropout_p = float(model_cfg.get("dropout", 0.0))
    return fusion_dim, prediction_horizon_years, dropout_p


class PVDegradationModel(nn.Module):
    """End-to-end multimodal PV degradation prediction pipeline.

    This model combines three synchronized inputs:
      - EL images (CNN backbone -> image embedding)
      - Physics-informed weather time-series (LSTM -> weather embedding)
      - Simulated sensor readings (MLP -> sensor embedding)

    Cross-modal attention (`FusionModule`) fuses the three embeddings into a
    single representation, which is then passed to a temporal regression head
    that predicts degradation (%) over the future prediction horizon.

    A second classification head simultaneously predicts the fault category
    (e.g., crack severity or dustiness) from the same fused representation.

    Uncertainty is estimated via Monte Carlo dropout by sampling multiple
    stochastic forward passes with dropout active.
    """

    FAULT_CLASSES = [
        "Healthy",
        "Minor Crack",
        "Moderate Crack",
        "Severe Crack",
        "Dusty",
        "Clean",
    ]

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        super().__init__()

        fusion_dim, prediction_horizon_years, dropout_p = _get_model_cfg(config_path)

        self.image_encoder = ImageEncoder(config_path=config_path)
        self.weather_encoder = WeatherEncoder(config_path=config_path)
        self.sensor_encoder = SensorEncoder(config_path=config_path)
        self.fusion = FusionModule(config_path=config_path)

        self.prediction_horizon_years = prediction_horizon_years

        self.regression_head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, self.prediction_horizon_years),
        )

        self.fault_classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 6),
        )

    def forward(self, image: Tensor, weather: Tensor, sensor: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass.

        Inputs:
          - image: (batch, 1, 300, 300)
          - weather: (batch, sequence_length, 3)
          - sensor: (batch, 4)

        Returns:
          - degradation predictions: (batch, prediction_horizon_years)
          - fault logits: (batch, 6)
        """

        image_embed = self.image_encoder(image)  # (B, 256)
        weather_embed = self.weather_encoder(weather)  # (B, 128)
        sensor_embed = self.sensor_encoder(sensor)  # (B, 64)

        fused_embed = self.fusion(image_embed, weather_embed, sensor_embed)  # (B, 256)
        degradation_preds = self.regression_head(fused_embed)  # (B, horizon)
        fault_logits = self.fault_classifier(fused_embed)  # (B, 6)
        return degradation_preds, fault_logits

    @torch.no_grad()
    def mc_predict(
        self,
        image: Tensor,
        weather: Tensor,
        sensor: Tensor,
        n_samples: int = 50,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run Monte Carlo dropout inference.

        Returns:
          - mean prediction: (batch, prediction_horizon_years)
          - std prediction:  (batch, prediction_horizon_years)
          - mean fault logits: (batch, 6)
        """

        if n_samples <= 0:
            raise ValueError(f"n_samples must be > 0; got {n_samples}")

        was_training = self.training

        # Enable dropout + LSTM stochasticity, but keep BatchNorm in eval mode.
        self.train()
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()

        degradation_list: list[Tensor] = []
        fault_logits_list: list[Tensor] = []
        for _ in range(n_samples):
            degradation_preds, fault_logits = self.forward(image=image, weather=weather, sensor=sensor)
            degradation_list.append(degradation_preds)
            fault_logits_list.append(fault_logits)

        degradation_stack = torch.stack(degradation_list, dim=0)  # (S, B, horizon)
        mean_degradation = degradation_stack.mean(dim=0)
        std_degradation = degradation_stack.std(dim=0, unbiased=False)

        fault_stack = torch.stack(fault_logits_list, dim=0)  # (S, B, 6)
        mean_fault_logits = fault_stack.mean(dim=0)

        self.train(was_training)
        return mean_degradation, std_degradation, mean_fault_logits

