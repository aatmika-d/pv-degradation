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

    fusion_dim = int(model_cfg.get("fusion_dim", 256))
    dropout_p = float(model_cfg.get("dropout", 0.0))
    return fusion_dim, dropout_p


def _choose_num_heads(d_model: int) -> int:
    # Prefer 8 heads for fusion_dim=256, but fall back safely.
    for nhead in (8, 4, 2, 1):
        if d_model % nhead == 0:
            return nhead
    return 1


class FusionModule(nn.Module):
    """Fuse three modalities for degradation prediction using cross-modal attention.

    Physical/ML motivation: degradation is driven by intertwined effects between
    visual morphology (EL images), temporal physics context (temperature/UV/RH),
    and auxiliary sensor observations. This module concatenates embeddings from
    the three encoders and applies a transformer encoder block so the modalities
    can attend to one another before producing a single fused representation.
    """

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        super().__init__()

        fusion_dim, dropout_p = _get_model_config(config_path)
        self.fusion_dim = fusion_dim

        # (image_embed, weather_embed, sensor_embed) -> concat = 256 + 128 + 64 = 448
        concat_dim = 448

        # Create 3 modality tokens from the concatenated vector so the transformer
        # can model cross-modal interactions.
        self.token_proj = nn.Linear(concat_dim, 3 * fusion_dim)
        self.token_dropout = nn.Dropout(p=dropout_p)

        self.pos_embed = nn.Parameter(torch.zeros(1, 3, fusion_dim))

        nhead = _choose_num_heads(fusion_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=nhead,
            dropout=dropout_p,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.out_dropout = nn.Dropout(p=dropout_p)
        self.out_proj = nn.Linear(fusion_dim, fusion_dim)

    def forward(self, image_embed: Tensor, weather_embed: Tensor, sensor_embed: Tensor) -> Tensor:
        """Fuse (image, weather, sensor) embeddings.

        Inputs:
          - image_embed: (batch, 256)
          - weather_embed: (batch, 128)
          - sensor_embed: (batch, 64)
        Returns:
          - fused embedding: (batch, 256)
        """

        concat_embed = torch.cat([image_embed, weather_embed, sensor_embed], dim=-1)  # (B, 448)

        # Convert concatenated vector into 3 tokens: one per modality.
        tokens = self.token_proj(concat_embed).view(-1, 3, self.fusion_dim)  # (B, 3, fusion_dim)
        tokens = self.token_dropout(tokens) + self.pos_embed

        fused_tokens = self.transformer(tokens)  # (B, 3, fusion_dim)
        fused = fused_tokens.mean(dim=1)  # (B, fusion_dim)

        fused = self.out_proj(self.out_dropout(fused))
        return fused

