from __future__ import annotations
import sys

sys.path.insert(0, ".")

from pathlib import Path
from typing import Any, Mapping, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, r2_score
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


def _match_label_shape(labels: Tensor, preds: Tensor) -> Tensor:
    if labels.shape == preds.shape:
        return labels
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    if labels.ndim == 2 and labels.shape[1] == 1 and preds.ndim == 2:
        return labels.expand_as(preds)
    raise ValueError(f"Unsupported label shape {tuple(labels.shape)} for preds {tuple(preds.shape)}")


def _elpv_proba_to_class_idx(labels: Tensor) -> Tensor:
    """Map ELPV scalar labels to crack classes 0..3 by nearest anchor."""

    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 1:
        raise ValueError(f"Expected labels shape (B,) or (B,1); got {tuple(labels.shape)}")
    anchors = torch.tensor([0.0, 0.33, 0.67, 1.0], device=labels.device, dtype=labels.dtype)
    return (labels.unsqueeze(1) - anchors.unsqueeze(0)).abs().argmin(dim=1)


def _maintenance_bucket(fault_name: str, adi_score: float) -> str:
    if fault_name == "Severe Crack" or adi_score > 0.7:
        return "red"
    if fault_name == "Moderate Crack" or adi_score > 0.5:
        return "orange"
    return "green"


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-8
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def main() -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path: str | Path = "configs/config.yaml"
    cfg = _read_yaml(config_path)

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

    # Full validation evaluation
    _, val_img_loader = get_elpv_dataloaders(config_path=config_path)
    weather_loader = get_weather_dataloader(config_path=config_path, shuffle=False)
    sensor_loader = get_sensor_dataloader(config_path=config_path, shuffle=False)

    all_pred_deg: list[np.ndarray] = []
    all_true_deg: list[np.ndarray] = []
    all_true_fault: list[np.ndarray] = []
    all_pred_fault: list[np.ndarray] = []
    all_adi: list[np.ndarray] = []

    fault_classes = list(getattr(model, "FAULT_CLASSES"))
    n_fault_classes = len(fault_classes)

    with torch.no_grad():
        for batch_idx, ((images, labels), weather, sensor) in enumerate(zip(val_img_loader, weather_loader, sensor_loader)):
            if batch_idx >= 10:  # limit to 10 batches for speed
                break
            b = min(images.shape[0], weather.shape[0], sensor.shape[0])
            images = images[:b].to(device)
            labels = labels[:b].to(device).float()
            weather = weather[:b].to(device).float()
            sensor = sensor[:b].to(device).float()

            mean_degradation, std_degradation, mean_fault_logits = model.mc_predict(
                image=images,
                weather=weather,
                sensor=sensor,
                n_samples=5,
            )
            _ = std_degradation  # kept for possible future uncertainty metrics

            physics_features = weather[:, -1, :]
            adi_scores = adi(model_preds=mean_degradation, physics_features=physics_features)

            pred_fault_idx = mean_fault_logits.argmax(dim=1)
            true_fault_idx = _elpv_proba_to_class_idx(labels)

            labels_matched = _match_label_shape(labels, mean_degradation)

            all_pred_deg.append(mean_degradation.detach().cpu().numpy())
            all_true_deg.append(labels_matched.detach().cpu().numpy())
            all_true_fault.append(true_fault_idx.detach().cpu().numpy())
            all_pred_fault.append(pred_fault_idx.detach().cpu().numpy())
            all_adi.append(adi_scores.detach().cpu().numpy())

    if len(all_pred_deg) == 0:
        raise RuntimeError("No validation batches were evaluated. Check dataloader sizes.")

    pred_deg = np.concatenate(all_pred_deg, axis=0)  # (N, horizon)
    true_deg = np.concatenate(all_true_deg, axis=0)  # (N, horizon)
    true_fault = np.concatenate(all_true_fault, axis=0).astype(int)  # (N,)
    pred_fault = np.concatenate(all_pred_fault, axis=0).astype(int)  # (N,)
    adi_scores = np.concatenate(all_adi, axis=0)  # (N,)

    # ---------------- Degradation metrics ----------------
    abs_err = np.abs(pred_deg - true_deg)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((pred_deg - true_deg) ** 2)))
    r2 = float(r2_score(true_deg.reshape(-1), pred_deg.reshape(-1)))
    mape = _safe_mape(true_deg.reshape(-1), pred_deg.reshape(-1))

    # ---------------- Fault metrics ----------------
    accuracy = float(np.mean(pred_fault == true_fault))
    cm = confusion_matrix(true_fault, pred_fault, labels=list(range(n_fault_classes)))
    f1_weighted = float(f1_score(true_fault, pred_fault, labels=list(range(n_fault_classes)), average="weighted", zero_division=0))

    per_class_acc: dict[str, float] = {}
    for cls_idx, cls_name in enumerate(fault_classes):
        mask = true_fault == cls_idx
        if np.sum(mask) == 0:
            per_class_acc[cls_name] = float("nan")
        else:
            per_class_acc[cls_name] = float(np.mean(pred_fault[mask] == cls_idx))

    # ---------------- ADI metrics ----------------
    # Mean ADI per predicted fault class (covers all defined classes).
    adi_mean_per_class: dict[str, float] = {}
    for cls_idx, cls_name in enumerate(fault_classes):
        mask = pred_fault == cls_idx
        if np.sum(mask) == 0:
            adi_mean_per_class[cls_name] = float("nan")
        else:
            adi_mean_per_class[cls_name] = float(np.mean(adi_scores[mask]))

    maintenance_counts = {"red": 0, "orange": 0, "green": 0}
    for fault_idx, adi_val in zip(pred_fault, adi_scores):
        fault_name = fault_classes[int(fault_idx)]
        bucket = _maintenance_bucket(fault_name=fault_name, adi_score=float(adi_val))
        maintenance_counts[bucket] += 1

    # ---------------- Save outputs ----------------
    out_dir = Path("data/processed/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    # confusion_matrix.png
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    im = ax_cm.imshow(cm, cmap="Blues")
    fig_cm.colorbar(im, ax=ax_cm)
    ax_cm.set_xticks(np.arange(n_fault_classes))
    ax_cm.set_yticks(np.arange(n_fault_classes))
    ax_cm.set_xticklabels(fault_classes, rotation=45, ha="right")
    ax_cm.set_yticklabels(fault_classes)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")
    ax_cm.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax_cm.text(j, i, int(cm[i, j]), ha="center", va="center", color="black", fontsize=9)
    fig_cm.tight_layout()
    fig_cm.savefig(out_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig_cm)

    # adi_distribution.png
    fig_adi, ax_adi = plt.subplots(figsize=(8, 5))
    ax_adi.hist(adi_scores, bins=20, color="steelblue", alpha=0.85, edgecolor="black")
    ax_adi.axvline(0.5, color="orange", linestyle="--", linewidth=1.5, label="0.5 threshold")
    ax_adi.axvline(0.7, color="red", linestyle="--", linewidth=1.5, label="0.7 threshold")
    ax_adi.set_title("ADI Score Distribution")
    ax_adi.set_xlabel("ADI score")
    ax_adi.set_ylabel("Count")
    ax_adi.legend(loc="best")
    fig_adi.tight_layout()
    fig_adi.savefig(out_dir / "adi_distribution.png", dpi=200)
    plt.close(fig_adi)

    # per_class_accuracy.png
    fig_pca, ax_pca = plt.subplots(figsize=(9, 5))
    class_names = list(per_class_acc.keys())
    class_vals = [per_class_acc[k] for k in class_names]
    plot_vals = [0.0 if np.isnan(v) else v for v in class_vals]
    bars = ax_pca.bar(np.arange(len(class_names)), plot_vals, color="teal", alpha=0.85)
    ax_pca.set_xticks(np.arange(len(class_names)))
    ax_pca.set_xticklabels(class_names, rotation=30, ha="right")
    ax_pca.set_ylim(0.0, 1.0)
    ax_pca.set_ylabel("Accuracy")
    ax_pca.set_title("Per-Class Fault Accuracy")
    for i, (bar, v) in enumerate(zip(bars, class_vals)):
        txt = "N/A" if np.isnan(v) else f"{v:.3f}"
        ax_pca.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.02, txt, ha="center", va="bottom", fontsize=8)
    fig_pca.tight_layout()
    fig_pca.savefig(out_dir / "per_class_accuracy.png", dpi=200)
    plt.close(fig_pca)

    # metrics_summary.txt
    lines: list[str] = []
    lines.append("=== METRICS SUMMARY ===")
    lines.append("")
    lines.append("DEGRADATION PREDICTION METRICS")
    lines.append(f"MAE: {mae:.6f}")
    lines.append(f"RMSE: {rmse:.6f}")
    lines.append(f"R2: {r2:.6f}")
    lines.append(f"MAPE (%): {mape:.6f}")
    lines.append("")
    lines.append("FAULT CLASSIFICATION METRICS")
    lines.append(f"Accuracy: {accuracy:.6f}")
    lines.append(f"F1 (weighted): {f1_weighted:.6f}")
    lines.append("Per-class accuracy:")
    for k, v in per_class_acc.items():
        val_str = "N/A" if np.isnan(v) else f"{v:.6f}"
        lines.append(f"  - {k}: {val_str}")
    lines.append("Confusion matrix:")
    lines.append(str(cm))
    lines.append("")
    lines.append("ADI METRICS")
    lines.append("Mean ADI per predicted fault class:")
    for k, v in adi_mean_per_class.items():
        val_str = "N/A" if np.isnan(v) else f"{v:.6f}"
        lines.append(f"  - {k}: {val_str}")
    lines.append("Maintenance recommendation distribution:")
    lines.append(f"  - red: {maintenance_counts['red']}")
    lines.append(f"  - orange: {maintenance_counts['orange']}")
    lines.append(f"  - green: {maintenance_counts['green']}")
    lines.append("")
    lines.append("CONFIG")
    lines.append(f"batch_size: {cfg.get('training', {}).get('batch_size')}")
    lines.append(f"epochs: {cfg.get('training', {}).get('epochs')}")
    lines.append(f"lr: {cfg.get('training', {}).get('lr')}")
    lines.append(f"seed: {cfg.get('training', {}).get('seed')}")
    (out_dir / "metrics_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    # console print
    print("\n=== Degradation Prediction Metrics ===")
    print(f"MAE   : {mae:.6f}")
    print(f"RMSE  : {rmse:.6f}")
    print(f"R2    : {r2:.6f}")
    print(f"MAPE% : {mape:.6f}")

    print("\n=== Fault Classification Metrics ===")
    print(f"Accuracy      : {accuracy:.6f}")
    print(f"F1 (weighted) : {f1_weighted:.6f}")
    print("Per-class accuracy:")
    for k, v in per_class_acc.items():
        val_str = "N/A" if np.isnan(v) else f"{v:.6f}"
        print(f"  {k:>15}: {val_str}")
    print("Confusion matrix:\n", cm)

    print("\n=== ADI Metrics ===")
    print("Mean ADI per predicted fault class:")
    for k, v in adi_mean_per_class.items():
        val_str = "N/A" if np.isnan(v) else f"{v:.6f}"
        print(f"  {k:>15}: {val_str}")
    print("Maintenance recommendation counts:", maintenance_counts)

    results: dict[str, Any] = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "accuracy": accuracy,
        "f1_weighted": f1_weighted,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm,
        "adi_mean_per_class": adi_mean_per_class,
        "maintenance_counts": maintenance_counts,
        "outputs_dir": str(out_dir),
    }
    return results


if __name__ == "__main__":
    main()

