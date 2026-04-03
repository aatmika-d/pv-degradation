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

    image_embed_dim = int(model_cfg.get("image_embed_dim", 256))
    dropout_p = float(model_cfg.get("dropout", 0.0))
    return image_embed_dim, dropout_p


def _replace_module(backbone: nn.Module, qualified_name: str, new_module: nn.Module) -> None:
    parts = qualified_name.split(".")
    parent: Any = backbone
    for p in parts[:-1]:
        if p.isdigit():
            parent = parent[int(p)]
        else:
            parent = getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def _adapt_first_conv_to_grayscale(backbone: nn.Module) -> None:
    """Change the first 3-channel Conv2d into a 1-channel Conv2d.

    The pretrained RGB weights are averaged across the channel dimension so the
    effective grayscale response keeps the same overall scale.
    """

    first_conv_name: str | None = None
    first_conv_module: nn.Conv2d | None = None
    for name, module in backbone.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            first_conv_name = name
            first_conv_module = module
            break

    if first_conv_module is None or first_conv_name is None:
        # Already grayscale-compatible or a different architecture than expected.
        return

    old = first_conv_module
    new = nn.Conv2d(
        in_channels=1,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=(old.bias is not None),
        padding_mode=old.padding_mode,
    )

    with torch.no_grad():
        # Average pretrained RGB kernels into a single grayscale kernel.
        new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        if old.bias is not None and new.bias is not None:
            new.bias.copy_(old.bias)

    _replace_module(backbone, first_conv_name, new)


class ImageEncoder(nn.Module):
    """Encode EL solar cell images into feature vectors for degradation prediction.

    Physical motivation: EfficientNet-derived features capture morphology and spatial
    patterns in electroluminescence (EL) images that correlate with degradation
    mechanisms (e.g., microcracks, recombination changes). The resulting embedding
    vectors condition the downstream temporal regression head.
    """

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        super().__init__()

        image_embed_dim, dropout_p = _get_model_config(config_path)

        # timm EfficientNet-B2 backbone returning pooled features (no classifier).
        import timm

        backbone = timm.create_model("efficientnet_b2", pretrained=True, num_classes=0, global_pool="avg")
        _adapt_first_conv_to_grayscale(backbone)

        self.backbone = backbone
        self.dropout = nn.Dropout(p=dropout_p)
        self.proj = nn.Linear(int(backbone.num_features), image_embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        features: Tensor = self.backbone(x)
        embedding: Tensor = self.proj(self.dropout(features))
        return embedding

