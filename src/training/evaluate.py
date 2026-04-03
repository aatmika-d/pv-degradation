from __future__ import annotations
import sys
sys.path.insert(0, '.')

from pathlib import Path
from typing import Mapping, Any, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from src.data.image_loader import get_elpv_dataloaders
from src.data.sensor_loader import get_sensor_dataloader
from src.data.weather_loader import get_weather_dataloader
from src.models.adi import AdaptiveDegradationIndex
from src.models.model import PVDegradationModel

sys.path.insert(0, ".")


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _match_label_shape(labels: Tensor, preds: Tensor) -> Tensor:
    if labels.shape == preds.shape:
        return labels
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    if labels.ndim == 2 and labels.shape[1] == 1 and preds.ndim == 2:
        return labels.expand_as(preds)
    raise ValueError(f"Unsupported label shape {tuple(labels.shape)} for preds {tuple(preds.shape)}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path: str | Path = "configs/config.yaml"
    _ = _read_yaml(config_path)  # ensure config exists / parseable

    ckpt_path = Path("checkpoints/best_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Best model checkpoint not found: {ckpt_path.as_posix()}")

    checkpoint = torch.load(ckpt_path, map_location=device)

    model = PVDegradationModel(config_path=config_path).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    adi = AdaptiveDegradationIndex().to(device)
    adi.load_state_dict(checkpoint["adi_state_dict"], strict=True)
    adi.eval()

    # Take one batch from each dataloader.
    _, val_img_loader = get_elpv_dataloaders(config_path=config_path)
    weather_loader = get_weather_dataloader(config_path=config_path, shuffle=False)
    sensor_loader = get_sensor_dataloader(config_path=config_path, shuffle=False)

    (images, labels), weather, sensor = next(iter(zip(val_img_loader, weather_loader, sensor_loader)))

    images = images.to(device)
    labels = labels.to(device).float()
    weather = weather.to(device).float()
    sensor = sensor.to(device).float()

    # MC Dropout inference: (mean, std, mean_fault_logits)
    mean_degradation, std_degradation, mean_fault_logits = model.mc_predict(
        image=images, weather=weather, sensor=sensor, n_samples=50
    )
    std_degradation = torch.abs(std_degradation)

    # ADI scores computed from predicted degradation and physics features.
    physics_features = weather[:, -1, :]  # (batch, 3)
    adi_scores = adi(model_preds=mean_degradation, physics_features=physics_features)  # (batch,)

    pred_fault_idx = mean_fault_logits.argmax(dim=1)  # (batch,)

    k = min(5, mean_degradation.shape[0])
    years = np.arange(1, mean_degradation.shape[1] + 1)

    mean_np = mean_degradation[:k].detach().cpu().numpy()  # (k, horizon)
    std_np = std_degradation[:k].detach().cpu().numpy()
    mean_np = mean_np - mean_np.min()  # shift so minimum is 0
    adi_np = adi_scores[:k].detach().cpu().numpy()
    pred_fault_np = pred_fault_idx[:k].detach().cpu().numpy().astype(int)

    fault_classes = getattr(model, "FAULT_CLASSES")

    for i in range(k):
        class_name = fault_classes[pred_fault_np[i]]
        print(f"Panel {i}: fault={class_name} | ADI={adi_np[i]:.4f}")

    # MAE metric on the batch (match label shape to horizon).
    labels_matched = _match_label_shape(labels[: mean_degradation.shape[0]], mean_degradation)
    mae = torch.mean(torch.abs(mean_degradation - labels_matched)).detach().cpu().item()
    print(f"Batch MAE: {mae:.6f}")

    # --- Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    # 1) Degradation curve with uncertainty band + 5 panels lines
    ax0 = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 1, k))
    for i in range(k):
        ax0.plot(years, mean_np[i], color=colors[i], label=f"Panel {i}")
        ax0.fill_between(years, mean_np[i] - std_np[i], mean_np[i] + std_np[i], color=colors[i], alpha=0.15)
    ax0.set_title("Degradation Prediction (mean +/- std)")
    ax0.set_xlabel("Year")
    ax0.set_ylabel("Degradation (%)")
    ax0.set_xticks(years)
    # Keep legend minimal; 5 panels only.
    ax0.legend(loc="best", fontsize=9)

    # 2) ADI bar chart with threshold coloring
    ax1 = axes[1]
    bar_colors: list[str] = []
    for v in adi_np:
        if v > 0.7:
            bar_colors.append("red")
        elif v > 0.5:
            bar_colors.append("orange")
        else:
            bar_colors.append("green")
    ax1.bar(np.arange(k), adi_np, color=bar_colors)
    ax1.set_title("Adaptive Degradation Index (ADI)")
    ax1.set_xlabel("Panel")
    ax1.set_ylabel("ADI (0-1)")
    ax1.set_xticks(np.arange(k))

    # 3) Fault classification horizontal bar chart
    ax2 = axes[2]
    y = np.arange(k)
    ax2.barh(y, pred_fault_np, color="steelblue", alpha=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"Panel {i}" for i in range(k)])
    ax2.set_title("Fault Classification")
    ax2.set_xlabel("Predicted class index")

    for i in range(k):
        class_name = fault_classes[pred_fault_np[i]]
        ax2.text(pred_fault_np[i] + 0.05, i, class_name, va="center", fontsize=9)

    out_path = Path("data/processed/degradation_results.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

