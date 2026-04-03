from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, cast

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


class AdaptiveDegradationIndex(nn.Module):
    """Adaptive Degradation Index (ADI) from predictions and physics features.

    Physical motivation: degradation risk is driven by multiple stressors.
    Thermal stress increases with module temperature above a baseline, UV
    stress scales with cumulative UV exposure, and moisture stress scales with
    module relative humidity. ADI combines the model-predicted degradation
    magnitude with these stresses using learnable weights to adaptively
    amplify or dampen the degradation signal under different environmental
    conditions.
    """

    def __init__(self) -> None:
        super().__init__()

        # Learnable weights for the three normalized stress factors.
        # Initialized to 1.0 so ADI starts near the unweighted baseline.
        self.stress_weights = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def forward(self, model_preds: Tensor, physics_features: Tensor) -> Tensor:
        """Compute ADI.

        Inputs:
          - model_preds: (batch, prediction_horizon_years)
          - physics_features: (batch, 3) with [temp_module, uv_dose, rh_module]
        Returns:
          - ADI in [0, 1]: (batch,)
        """

        if physics_features.shape[-1] != 3:
            raise ValueError(f"physics_features must have shape (batch, 3); got {tuple(physics_features.shape)}")

        temp_module = physics_features[:, 0]
        uv_dose = physics_features[:, 1]
        rh_module = physics_features[:, 2]

        # Stress factors in [0, 1]
        thermal_stress = torch.clamp((temp_module - 25.0) / 50.0, 0.0, 1.0)
        uv_stress = torch.clamp(uv_dose / 1000.0, 0.0, 1.0)
        moisture_stress = torch.clamp(rh_module / 100.0, 0.0, 1.0)

        stresses = torch.stack([thermal_stress, uv_stress, moisture_stress], dim=-1)  # (B, 3)

        # Weighted combination into a single stress factor.
        # (B,) where weights are broadcast across batch.
        stress_factor = (stresses * self.stress_weights).sum(dim=-1)

        # Use mean of horizon predictions as the baseline degradation magnitude.
        baseline = model_preds.mean(dim=1)  # (B,)
        adi_raw = baseline * (1.0 + stress_factor)  # (B,)

        # Normalize to [0, 1] with sigmoid.
        adi = torch.sigmoid(adi_raw)
        return adi

