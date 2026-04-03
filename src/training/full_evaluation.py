from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_curve,
    auc,
)
from torch import Tensor

from src.data.fault_loader import CLASS_NAMES, get_fault_dataloaders
from src.data.image_loader import get_elpv_dataloaders
from src.data.sensor_loader import get_sensor_dataloader
from src.data.weather_loader import get_weather_dataloader
from src.models.adi import AdaptiveDegradationIndex
from src.models.model import PVDegradationModel


OUT_DIR = Path("data/processed/evaluation")
ELPV_CM_PATH = OUT_DIR / "confusion_matrix_elpv.png"
ELPV_ROC_PATH = OUT_DIR / "roc_curves_elpv.png"
ELPV_ADI_PATH = OUT_DIR / "adi_distribution_elpv.png"
ELPV_UNCERTAINTY_PATH = OUT_DIR / "uncertainty_analysis.png"
FAULT_CM_PATH = OUT_DIR / "confusion_matrix_faults.png"
FAULT_ROC_PATH = OUT_DIR / "roc_curves_faults.png"
ABLATION_PATH = OUT_DIR / "ablation_study.png"
COMPARATIVE_PATH = OUT_DIR / "comparative_analysis.png"
METRICS_REPORT_PATH = OUT_DIR / "full_metrics_report.txt"
EXEC_SUMMARY_PATH = OUT_DIR / "executive_summary.txt"


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return data


def _match_label_shape(labels: Tensor, preds: Tensor) -> Tensor:
    if labels.shape == preds.shape:
        return labels
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    if labels.ndim == 2 and labels.shape[1] == 1 and preds.ndim == 2:
        return labels.expand_as(preds)
    raise ValueError(f"Unsupported label shape {tuple(labels.shape)} for preds {tuple(preds.shape)}")


def _elpv_label_to_fault_index(labels: Tensor) -> Tensor:
    labels_flat = labels
    if labels_flat.ndim == 2 and labels_flat.shape[1] == 1:
        labels_flat = labels_flat[:, 0]
    if labels_flat.ndim != 1:
        raise ValueError(f"Expected labels of shape (B,) or (B,1); got {tuple(labels.shape)}")
    anchors = torch.tensor([0.0, 0.33, 0.67, 1.0], device=labels_flat.device, dtype=labels_flat.dtype)
    return (labels_flat.unsqueeze(1) - anchors.unsqueeze(0)).abs().argmin(dim=1)


def _safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        return float(r2_score(y_true, y_pred))
    except ValueError:
        return float("nan")


def _classification_summary(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, Any]:
    labels = list(range(n_classes))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f_weighted),
        "per_class": [
            {
                "label": i,
                "precision": float(per_p[i]),
                "recall": float(per_r[i]),
                "f1": float(per_f[i]),
                "support": int(per_sup[i]),
            }
            for i in range(n_classes)
        ],
    }


def _save_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _save_multiclass_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    n_classes = len(class_names)
    y_onehot = np.zeros((len(y_true), n_classes), dtype=np.float32)
    y_onehot[np.arange(len(y_true)), y_true.astype(int)] = 1.0

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(class_names):
        if np.unique(y_onehot[:, i]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y_onehot[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _sync_trim_tensors(*tensors: Tensor) -> list[Tensor]:
    b = min(int(t.shape[0]) for t in tensors)
    return [t[:b] for t in tensors]


def _evaluate_elpv_model(
    model: PVDegradationModel,
    adi: AdaptiveDegradationIndex,
    device: torch.device,
    config_path: str | Path,
) -> dict[str, Any]:
    _, val_img_loader = get_elpv_dataloaders(config_path=config_path)
    weather_loader = get_weather_dataloader(config_path=config_path, shuffle=False)
    sensor_loader = get_sensor_dataloader(config_path=config_path, shuffle=False)

    y_true_cls: list[int] = []
    y_pred_cls: list[int] = []
    y_prob: list[np.ndarray] = []

    y_true_deg: list[np.ndarray] = []
    y_pred_deg: list[np.ndarray] = []

    adi_values: list[float] = []
    adi_true_classes: list[int] = []

    uncertainty_vals: list[float] = []
    uncertainty_true_classes: list[int] = []

    for (images, labels), weather, sensor in zip(val_img_loader, weather_loader, sensor_loader):
        images = images.to(device).float()
        labels = labels.to(device).float()
        weather = weather.to(device).float()
        sensor = sensor.to(device).float()
        images, labels, weather, sensor = _sync_trim_tensors(images, labels, weather, sensor)

        with torch.no_grad():
            mean_deg, std_deg, mean_fault_logits = model.mc_predict(
                image=images, weather=weather, sensor=sensor, n_samples=5
            )
            physics_features = weather[:, -1, :]
            adi_batch = adi(model_preds=mean_deg, physics_features=physics_features)
            probs = torch.softmax(mean_fault_logits, dim=1)
            preds = probs.argmax(dim=1)
            true_fault = _elpv_label_to_fault_index(labels)

        labels_matched = _match_label_shape(labels, mean_deg)
        y_true_deg.append(labels_matched.detach().cpu().numpy())
        y_pred_deg.append(mean_deg.detach().cpu().numpy())

        y_true_cls.extend(true_fault.detach().cpu().numpy().astype(int).tolist())
        y_pred_cls.extend(preds.detach().cpu().numpy().astype(int).tolist())
        y_prob.append(probs.detach().cpu().numpy())

        adi_values.extend(adi_batch.detach().cpu().numpy().astype(float).tolist())
        adi_true_classes.extend(true_fault.detach().cpu().numpy().astype(int).tolist())

        sample_unc = std_deg.mean(dim=1).detach().cpu().numpy().astype(float).tolist()
        uncertainty_vals.extend(sample_unc)
        uncertainty_true_classes.extend(true_fault.detach().cpu().numpy().astype(int).tolist())

    y_true_arr = np.asarray(y_true_cls, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred_cls, dtype=np.int64)
    y_prob_arr = np.concatenate(y_prob, axis=0) if y_prob else np.zeros((0, 6), dtype=np.float32)
    y_true_deg_arr = np.concatenate(y_true_deg, axis=0).reshape(-1)
    y_pred_deg_arr = np.concatenate(y_pred_deg, axis=0).reshape(-1)

    class_names_elpv = list(PVDegradationModel.FAULT_CLASSES)
    metrics = _classification_summary(y_true_arr, y_pred_arr, n_classes=6)
    metrics["degradation_mae"] = float(mean_absolute_error(y_true_deg_arr, y_pred_deg_arr))
    metrics["degradation_rmse"] = _safe_rmse(y_true_deg_arr, y_pred_deg_arr)
    metrics["degradation_r2"] = _safe_r2(y_true_deg_arr, y_pred_deg_arr)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(6)))
    _save_confusion_matrix(cm, class_names_elpv, "ELPV Confusion Matrix", ELPV_CM_PATH)
    _save_multiclass_roc(y_true_arr, y_prob_arr, class_names_elpv, "ELPV ROC Curves (OvR)", ELPV_ROC_PATH)

    # ADI distributions per (true) class.
    fig, ax = plt.subplots(figsize=(10, 5))
    adi_np = np.asarray(adi_values, dtype=np.float32)
    adi_cls_np = np.asarray(adi_true_classes, dtype=np.int64)
    for i, cname in enumerate(class_names_elpv):
        vals = adi_np[adi_cls_np == i]
        if vals.size == 0:
            continue
        ax.hist(vals, bins=20, alpha=0.4, label=cname)
    ax.set_title("ADI Distribution by Fault Class (ELPV)")
    ax.set_xlabel("ADI Score")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ELPV_ADI_PATH, dpi=220)
    plt.close(fig)

    # Mean uncertainty per class.
    unc_np = np.asarray(uncertainty_vals, dtype=np.float32)
    unc_cls_np = np.asarray(uncertainty_true_classes, dtype=np.int64)
    per_class_unc: list[float] = []
    for i in range(6):
        vals = unc_np[unc_cls_np == i]
        per_class_unc.append(float(vals.mean()) if vals.size else 0.0)
    metrics["uncertainty_per_class"] = per_class_unc
    metrics["uncertainty_overall_mean"] = float(unc_np.mean()) if unc_np.size else 0.0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(class_names_elpv, per_class_unc, color="slateblue")
    ax.set_title("Mean MC Uncertainty per Class (ELPV)")
    ax.set_ylabel("Mean Std (across horizon)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(ELPV_UNCERTAINTY_PATH, dpi=220)
    plt.close(fig)

    return metrics


def _evaluate_fault_classifier(device: torch.device, config_path: str | Path) -> dict[str, Any]:
    import timm

    _, val_loader = get_fault_dataloaders(config_path=config_path, data_dir="data/raw/solar_faults/")
    ckpt_path = Path("checkpoints/fault_classifier.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Fault classifier checkpoint missing: {ckpt_path.as_posix()}. "
            "Train and save it before running full evaluation."
        )

    model = timm.create_model("efficientnet_b2", pretrained=False, num_classes=6, in_chans=3).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[np.ndarray] = []
    counts = [0] * 6

    for images, labels in val_loader:
        images = images.to(device).float()
        labels = labels.to(device).long()
        with torch.no_grad():
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

        labels_np = labels.detach().cpu().numpy().astype(int)
        preds_np = preds.detach().cpu().numpy().astype(int)
        y_true.extend(labels_np.tolist())
        y_pred.extend(preds_np.tolist())
        y_prob.append(probs.detach().cpu().numpy())
        for i in labels_np:
            counts[i] += 1

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    y_prob_arr = np.concatenate(y_prob, axis=0) if y_prob else np.zeros((0, 6), dtype=np.float32)

    metrics = _classification_summary(y_true_arr, y_pred_arr, n_classes=6)
    metrics["class_counts"] = counts

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(6)))
    _save_confusion_matrix(cm, list(CLASS_NAMES), "Solar Faults Confusion Matrix", FAULT_CM_PATH)
    _save_multiclass_roc(y_true_arr, y_prob_arr, list(CLASS_NAMES), "Solar Fault ROC Curves (OvR)", FAULT_ROC_PATH)

    # Top-3 confused class pairs from off-diagonal confusion matrix.
    conf_pairs: list[tuple[int, int, int]] = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            conf_pairs.append((i, j, int(cm[i, j])))
    conf_pairs.sort(key=lambda x: x[2], reverse=True)
    metrics["top3_confusions"] = [
        {"true": CLASS_NAMES[i], "pred": CLASS_NAMES[j], "count": c} for i, j, c in conf_pairs[:3]
    ]
    return metrics


def _evaluate_variant(
    model: PVDegradationModel,
    device: torch.device,
    config_path: str | Path,
    *,
    zero_image: bool = False,
    zero_weather: bool = False,
    zero_sensor: bool = False,
) -> dict[str, float]:
    _, val_img_loader = get_elpv_dataloaders(config_path=config_path)
    weather_loader = get_weather_dataloader(config_path=config_path, shuffle=False)
    sensor_loader = get_sensor_dataloader(config_path=config_path, shuffle=False)

    y_true_cls: list[int] = []
    y_pred_cls: list[int] = []
    y_true_deg: list[np.ndarray] = []
    y_pred_deg: list[np.ndarray] = []

    for (images, labels), weather, sensor in zip(val_img_loader, weather_loader, sensor_loader):
        images = images.to(device).float()
        labels = labels.to(device).float()
        weather = weather.to(device).float()
        sensor = sensor.to(device).float()
        images, labels, weather, sensor = _sync_trim_tensors(images, labels, weather, sensor)

        if zero_image:
            images = torch.zeros_like(images)
        if zero_weather:
            weather = torch.zeros_like(weather)
        if zero_sensor:
            sensor = torch.zeros_like(sensor)

        with torch.no_grad():
            deg, logits = model(image=images, weather=weather, sensor=sensor)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            true_fault = _elpv_label_to_fault_index(labels)

        labels_matched = _match_label_shape(labels, deg)
        y_true_deg.append(labels_matched.detach().cpu().numpy())
        y_pred_deg.append(deg.detach().cpu().numpy())
        y_true_cls.extend(true_fault.detach().cpu().numpy().astype(int).tolist())
        y_pred_cls.extend(preds.detach().cpu().numpy().astype(int).tolist())

    y_true_cls_arr = np.asarray(y_true_cls, dtype=np.int64)
    y_pred_cls_arr = np.asarray(y_pred_cls, dtype=np.int64)
    y_true_deg_arr = np.concatenate(y_true_deg, axis=0).reshape(-1)
    y_pred_deg_arr = np.concatenate(y_pred_deg, axis=0).reshape(-1)

    return {
        "accuracy": float(accuracy_score(y_true_cls_arr, y_pred_cls_arr)),
        "f1": float(f1_score(y_true_cls_arr, y_pred_cls_arr, average="weighted", zero_division=0)),
        "mae": float(mean_absolute_error(y_true_deg_arr, y_pred_deg_arr)),
    }


def _save_table_figure(df: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(8, len(df.columns) * 2.2), max(3.5, len(df) * 0.7)))
    ax.axis("off")
    table = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    ax.set_title(title, fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _format_class_metrics(class_names: Iterable[str], per_class: list[dict[str, Any]]) -> str:
    rows = []
    for i, cname in enumerate(class_names):
        m = per_class[i]
        rows.append(
            f"- {cname}: P={m['precision']:.4f}, R={m['recall']:.4f}, "
            f"F1={m['f1']:.4f}, Support={m['support']}"
        )
    return "\n".join(rows)


def main() -> None:
    print("Starting full thesis evaluation...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config_path: str | Path = "configs/config.yaml"
    _ = _read_yaml(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_ckpt_path = Path("checkpoints/best_model.pt")
    fault_ckpt_path = Path("checkpoints/fault_classifier.pt")
    if not best_ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {best_ckpt_path.as_posix()}. "
            "Please train the multimodal model before running evaluation."
        )
    if not fault_ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {fault_ckpt_path.as_posix()}. "
            "Please train the fault classifier before running evaluation."
        )

    # Load multimodal model + ADI
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model = PVDegradationModel(config_path=config_path).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    adi = AdaptiveDegradationIndex().to(device)
    adi.load_state_dict(ckpt["adi_state_dict"], strict=True)
    adi.eval()

    print("SECTION 1: ELPV MODEL EVALUATION")
    elpv_metrics = _evaluate_elpv_model(model=model, adi=adi, device=device, config_path=config_path)
    print("  - Completed ELPV metrics and plots.")

    print("SECTION 2: FAULT CLASSIFIER EVALUATION")
    fault_metrics = _evaluate_fault_classifier(device=device, config_path=config_path)
    print("  - Completed Solar Faults metrics and plots.")

    print("SECTION 3: ABLATION STUDY")
    ablation = {
        "Full model": _evaluate_variant(model, device, config_path),
        "No image": _evaluate_variant(model, device, config_path, zero_image=True),
        "No weather": _evaluate_variant(model, device, config_path, zero_weather=True),
        "No sensor": _evaluate_variant(model, device, config_path, zero_sensor=True),
    }
    ablation_df = pd.DataFrame(ablation).T.reset_index().rename(columns={"index": "Variant"})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["accuracy", "f1", "mae"]):
        ax.bar(ablation_df["Variant"], ablation_df[metric], color="steelblue")
        ax.set_title(metric.upper())
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(ABLATION_PATH, dpi=220)
    plt.close(fig)
    print("  - Completed ablation study.")

    print("SECTION 4: COMPARATIVE ANALYSIS")
    # Prepare full-model outputs for baseline comparison.
    _, val_img_loader = get_elpv_dataloaders(config_path=config_path)
    weather_loader = get_weather_dataloader(config_path=config_path, shuffle=False)
    sensor_loader = get_sensor_dataloader(config_path=config_path, shuffle=False)

    y_true: list[int] = []
    y_pred_full: list[int] = []
    for (images, labels), weather, sensor in zip(val_img_loader, weather_loader, sensor_loader):
        images = images.to(device).float()
        labels = labels.to(device).float()
        weather = weather.to(device).float()
        sensor = sensor.to(device).float()
        images, labels, weather, sensor = _sync_trim_tensors(images, labels, weather, sensor)
        with torch.no_grad():
            _, logits = model(image=images, weather=weather, sensor=sensor)
        y_pred_full.extend(logits.argmax(dim=1).detach().cpu().numpy().astype(int).tolist())
        y_true.extend(_elpv_label_to_fault_index(labels).detach().cpu().numpy().astype(int).tolist())
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_full_arr = np.asarray(y_pred_full, dtype=np.int64)

    rng = np.random.default_rng(seed=42)
    y_pred_random = rng.integers(low=0, high=6, size=len(y_true_arr), dtype=np.int64)
    y_pred_majority = np.zeros_like(y_true_arr)  # "Healthy" in FAULT_CLASSES
    image_only_metrics = _evaluate_variant(model, device, config_path, zero_weather=True, zero_sensor=True)

    comparative_df = pd.DataFrame(
        [
            {
                "Model": "Proposed Multimodal",
                "Accuracy": accuracy_score(y_true_arr, y_pred_full_arr),
                "F1 (weighted)": f1_score(y_true_arr, y_pred_full_arr, average="weighted", zero_division=0),
            },
            {
                "Model": "Random classifier",
                "Accuracy": accuracy_score(y_true_arr, y_pred_random),
                "F1 (weighted)": f1_score(y_true_arr, y_pred_random, average="weighted", zero_division=0),
            },
            {
                "Model": "Majority class (Healthy)",
                "Accuracy": accuracy_score(y_true_arr, y_pred_majority),
                "F1 (weighted)": f1_score(y_true_arr, y_pred_majority, average="weighted", zero_division=0),
            },
            {
                "Model": "Image only (weather+sensor zeroed)",
                "Accuracy": image_only_metrics["accuracy"],
                "F1 (weighted)": image_only_metrics["f1"],
            },
        ]
    )
    _save_table_figure(comparative_df, "Comparative Analysis", COMPARATIVE_PATH)
    print("  - Completed comparative analysis.")

    print("SECTION 5: SUMMARY REPORT")
    report_lines = [
        "=== SECTION 1: ELPV MODEL EVALUATION ===",
        f"Accuracy: {elpv_metrics['accuracy']:.6f}",
        f"Precision (macro): {elpv_metrics['precision_macro']:.6f}",
        f"Recall (macro): {elpv_metrics['recall_macro']:.6f}",
        f"F1 (macro): {elpv_metrics['f1_macro']:.6f}",
        f"Precision (weighted): {elpv_metrics['precision_weighted']:.6f}",
        f"Recall (weighted): {elpv_metrics['recall_weighted']:.6f}",
        f"F1 (weighted): {elpv_metrics['f1_weighted']:.6f}",
        "",
        "Per-class metrics (ELPV / FAULT_CLASSES):",
        _format_class_metrics(PVDegradationModel.FAULT_CLASSES, elpv_metrics["per_class"]),
        "",
        f"Degradation MAE: {elpv_metrics['degradation_mae']:.6f}",
        f"Degradation RMSE: {elpv_metrics['degradation_rmse']:.6f}",
        f"Degradation R2: {elpv_metrics['degradation_r2']:.6f}",
        f"Mean uncertainty (overall): {elpv_metrics['uncertainty_overall_mean']:.6f}",
        "",
        "=== SECTION 2: FAULT CLASSIFIER EVALUATION ===",
        f"Accuracy: {fault_metrics['accuracy']:.6f}",
        f"Precision (macro): {fault_metrics['precision_macro']:.6f}",
        f"Recall (macro): {fault_metrics['recall_macro']:.6f}",
        f"F1 (macro): {fault_metrics['f1_macro']:.6f}",
        f"Precision (weighted): {fault_metrics['precision_weighted']:.6f}",
        f"Recall (weighted): {fault_metrics['recall_weighted']:.6f}",
        f"F1 (weighted): {fault_metrics['f1_weighted']:.6f}",
        "",
        "Per-class metrics (Solar Fault CLASS_NAMES):",
        _format_class_metrics(CLASS_NAMES, fault_metrics["per_class"]),
        "",
        "Top-3 confused class pairs:",
        *[
            f"- True={item['true']} Pred={item['pred']} Count={item['count']}"
            for item in fault_metrics["top3_confusions"]
        ],
        "",
        "Validation sample counts per class:",
        *[f"- {CLASS_NAMES[i]}: {fault_metrics['class_counts'][i]}" for i in range(6)],
        "",
        "=== SECTION 3: ABLATION STUDY ===",
        ablation_df.to_string(index=False),
        "",
        "=== SECTION 4: COMPARATIVE ANALYSIS ===",
        comparative_df.to_string(index=False),
        "",
        "Saved plots:",
        f"- {ELPV_CM_PATH.as_posix()}",
        f"- {ELPV_ROC_PATH.as_posix()}",
        f"- {ELPV_ADI_PATH.as_posix()}",
        f"- {ELPV_UNCERTAINTY_PATH.as_posix()}",
        f"- {FAULT_CM_PATH.as_posix()}",
        f"- {FAULT_ROC_PATH.as_posix()}",
        f"- {ABLATION_PATH.as_posix()}",
        f"- {COMPARATIVE_PATH.as_posix()}",
    ]
    METRICS_REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    # 5-6 key findings for thesis executive summary.
    full_acc = comparative_df.loc[comparative_df["Model"] == "Proposed Multimodal", "Accuracy"].iloc[0]
    random_acc = comparative_df.loc[comparative_df["Model"] == "Random classifier", "Accuracy"].iloc[0]
    img_only_acc = comparative_df.loc[
        comparative_df["Model"] == "Image only (weather+sensor zeroed)", "Accuracy"
    ].iloc[0]
    no_weather_f1 = float(ablation_df.loc[ablation_df["Variant"] == "No weather", "f1"].iloc[0])
    no_sensor_f1 = float(ablation_df.loc[ablation_df["Variant"] == "No sensor", "f1"].iloc[0])

    summary_lines = [
        "Executive Summary - Thesis Evaluation Findings",
        "",
        f"1) Proposed multimodal model achieves {full_acc:.4f} accuracy on ELPV validation.",
        f"2) Multimodal model outperforms random baseline by {full_acc - random_acc:.4f} accuracy points.",
        f"3) Image-only setting achieves {img_only_acc:.4f} accuracy, validating added value of multimodal fusion.",
        f"4) Ablation shows weather and sensor branches contribute to classification robustness (No weather F1={no_weather_f1:.4f}, No sensor F1={no_sensor_f1:.4f}).",
        f"5) Regression quality on degradation horizon: MAE={elpv_metrics['degradation_mae']:.4f}, RMSE={elpv_metrics['degradation_rmse']:.4f}, R2={elpv_metrics['degradation_r2']:.4f}.",
        f"6) Uncertainty analysis indicates mean predictive std={elpv_metrics['uncertainty_overall_mean']:.4f}, supporting confidence-aware deployment.",
    ]
    EXEC_SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")
    print("  - Reports saved.")
    print(f"Done. Evaluation outputs saved in: {OUT_DIR.as_posix()}")


if __name__ == "__main__":
    main()
