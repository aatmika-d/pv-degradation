from __future__ import annotations
import sys
sys.path.insert(0, '.')
import os
import random
from pathlib import Path
from typing import Any, Mapping, cast

import numpy as np
import torch
import torch.nn as nn
import wandb
from torch import Tensor

from src.data.image_loader import get_elpv_dataloaders
from src.data.sensor_loader import get_sensor_dataloader
from src.data.weather_loader import get_weather_dataloader
from src.models.adi import AdaptiveDegradationIndex
from src.models.model import PVDegradationModel


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Determinism improves reproducibility at the cost of performance.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _match_label_shape(labels: Tensor, preds: Tensor) -> Tensor:
    """Broadcast scalar labels to (batch, prediction_horizon_years) when needed."""

    if labels.shape == preds.shape:
        return labels

    # Common cases:
    # - labels: (B,) -> (B, 1)
    # - labels: (B, 1) -> broadcast to (B, horizon)
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    if labels.ndim == 2 and labels.shape[1] == 1 and preds.ndim == 2:
        return labels.expand_as(preds)

    raise ValueError(f"Unsupported label shape {tuple(labels.shape)} for preds {tuple(preds.shape)}")


def train_one_epoch(
    *,
    model: PVDegradationModel,
    adi: AdaptiveDegradationIndex,
    dataloaders: tuple,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    adi.train()

    image_loader, weather_loader, sensor_loader = dataloaders

    mse_loss_fn = nn.MSELoss()
    ce_loss_fn = nn.CrossEntropyLoss()
    epoch_loss = 0.0
    epoch_mse_loss = 0.0
    epoch_fault_loss = 0.0
    n_batches = 0

    weather_iter = iter(weather_loader)
    sensor_iter = iter(sensor_loader)

    for (image, labels) in image_loader:
        try:
            weather = next(weather_iter)
        except StopIteration:
            weather_iter = iter(weather_loader)
            weather = next(weather_iter)
        try:
            sensor = next(sensor_iter)
        except StopIteration:
            sensor_iter = iter(sensor_loader)
            sensor = next(sensor_iter)
        image = image.to(device)
        labels = labels.to(device).float()
        weather = weather.to(device).float()
        sensor = sensor.to(device).float()

        degradation_preds, fault_logits = model(image=image, weather=weather, sensor=sensor)
        degradation_preds = degradation_preds.float()
        labels_matched = _match_label_shape(labels, degradation_preds)

        adi_out = adi(model_preds=degradation_preds, physics_features=weather[:, -1, :])

        mse_loss = mse_loss_fn(degradation_preds, labels_matched)
        # ADI regularization term (scalar) encourages the learned ADI weighting to remain
        # stable while still allowing it to amplify/de-amplify degradation predictions.
        adi_reg = adi_out.mean()
        # Convert ELPV proba labels to fault class indices (Healthy..Severe cracks).
        # ELPV labels are typically: 0.0, 0.33, 0.67, 1.0.
        labels_for_fault = labels
        if labels_for_fault.ndim == 2 and labels_for_fault.shape[1] == 1:
            labels_for_fault = labels_for_fault[:, 0]
        if labels_for_fault.ndim != 1:
            raise ValueError(
                f"Expected ELPV proba labels of shape (batch,) or (batch,1); got {tuple(labels_for_fault.shape)}"
            )

        anchors = torch.tensor([0.0, 0.33, 0.67, 1.0], device=labels_for_fault.device, dtype=labels_for_fault.dtype)
        fault_labels = (labels_for_fault.unsqueeze(1) - anchors.unsqueeze(0)).abs().argmin(dim=1)

        fault_loss = ce_loss_fn(fault_logits, fault_labels)

        loss = mse_loss + adi_reg + 0.5 * fault_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        epoch_loss += float(loss.item())
        epoch_mse_loss += float(mse_loss.item())
        epoch_fault_loss += float(fault_loss.item())
        n_batches += 1

    avg_loss = epoch_loss / max(1, n_batches)
    avg_mse_loss = epoch_mse_loss / max(1, n_batches)
    avg_fault_loss = epoch_fault_loss / max(1, n_batches)
    return avg_loss, avg_mse_loss, avg_fault_loss


def main() -> None:
    config_path: str | Path = "configs/config.yaml"
    cfg = _read_yaml(config_path)

    training = cfg.get("training", {})
    if not isinstance(training, Mapping):
        raise ValueError("Expected `training` to be a mapping in configs/config.yaml")

    seed = int(training.get("seed", 42))
    batch_size = int(training.get("batch_size", 32))
    epochs = int(training.get("epochs", 100))
    lr = float(training.get("lr", 1e-4))

    _set_reproducibility(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataloaders
    train_img_loader, _ = get_elpv_dataloaders(config_path=config_path)
    train_weather_loader = get_weather_dataloader(config_path=config_path, shuffle=False, num_workers=0)
    train_sensor_loader = get_sensor_dataloader(config_path=config_path, shuffle=False, num_workers=0)

    # Instantiate model + ADI
    model = PVDegradationModel(config_path=config_path).to(device)
    adi = AdaptiveDegradationIndex().to(device)

    # Optimizer over BOTH sets of learnable parameters
    optimizer = torch.optim.Adam(list(model.parameters()) + list(adi.parameters()), lr=lr)

    # Wandb logging
    wandb.init(config=dict(cfg), mode = "disabled")

    best_loss = float("inf")
    out_path = Path("checkpoints/best_model.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        avg_loss, mse_loss, fault_loss = train_one_epoch(
            model=model,
            adi=adi,
            dataloaders=(train_img_loader, train_weather_loader, train_sensor_loader),
            optimizer=optimizer,
            device=device,
        )

        wandb.log(
            {
                "train/mse_loss": mse_loss,
                "train/fault_loss": fault_loss,
                "train/total_loss": avg_loss,
                "epoch": epoch,
            }
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "adi_state_dict": adi.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_loss": best_loss,
                },
                out_path,
            )

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:>4}/{epochs} | loss={avg_loss:.6f}")


if __name__ == "__main__":
    # Avoid wandb creating extra runs when imported.
    os.environ.setdefault("WANDB_SILENT", "true")
    main()

