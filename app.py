import sys
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image
from torch import Tensor
from torch import nn

import matplotlib.pyplot as plt

from src.models.adi import AdaptiveDegradationIndex
from src.models.model import PVDegradationModel

CLASS_NAMES = [
    "Clean",
    "Dusty",
    "Bird-Drop",
    "Snow-Covered",
    "Physical-Damage",
    "Electrical-Damage",
]


def _preprocess_image_to_tensor(image_file) -> Tensor:
    """Convert uploaded panel image to normalized grayscale tensor (1,1,300,300)."""

    mean = 0.5
    std = 0.5

    im = Image.open(image_file).convert("L")  # grayscale
    im = im.resize((300, 300), resample=Image.BILINEAR)
    arr = np.asarray(im, dtype="float32")  # (H,W) in [0,255]
    x = torch.from_numpy(arr).unsqueeze(0)  # (1,H,W)
    x = x / 255.0
    x = (x - mean) / std
    x = x.unsqueeze(0)  # (1,1,300,300)
    return x


@st.cache_resource(show_spinner=False)
def _load_model_and_adi(device: torch.device) -> tuple[PVDegradationModel, AdaptiveDegradationIndex]:
    ckpt_path = Path("checkpoints/best_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path.as_posix()}")

    checkpoint = torch.load(ckpt_path, map_location=device)

    model = PVDegradationModel(config_path="configs/config.yaml").to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    adi = AdaptiveDegradationIndex().to(device)
    adi.load_state_dict(checkpoint["adi_state_dict"], strict=True)
    adi.eval()

    return model, adi


def _preprocess_surface_image_to_tensor(image_file) -> Tensor:
    """Convert uploaded surface image to ImageNet-normalized RGB tensor (1,3,224,224)."""

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    im = Image.open(image_file).convert("RGB")
    im = im.resize((224, 224), resample=Image.BILINEAR)
    arr = np.asarray(im, dtype="float32")
    x = torch.from_numpy(arr).permute(2, 0, 1)
    x = x / 255.0
    x = (x - mean) / std
    x = x.unsqueeze(0)
    return x


@st.cache_resource(show_spinner=False)
def _load_fault_classifier(device: torch.device) -> nn.Module:
    ckpt_path = Path("checkpoints/fault_classifier.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path.as_posix()}")

    model = timm.create_model("efficientnet_b2", pretrained=False, num_classes=6, in_chans=3).to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _random_weather_sensor(
    *,
    seq_len: int,
    module_temp_c: float,
    rh_percent: float,
    voltage_v: float,
    current_a: float,
) -> tuple[Tensor, Tensor]:
    """simulated weather/sensor tensors until we wire real data sources.

    Weather tensor is shaped (1, seq_len, 3) with features:
      [temp_module, uv_dose, rh_module]
    Sensor tensor is shaped (1, 4) with features:
      [voltage_oc, current_sc, power_output, humidity_sensor]
    """

    # Weather: use user-provided temperature/humidity but randomize UV dose for now.
    uv_dose = torch.rand((1, seq_len), dtype=torch.float32) * 2000.0  # arbitrary scale
    temp_module = torch.full((1, seq_len), float(module_temp_c), dtype=torch.float32)
    rh_module = torch.full((1, seq_len), float(rh_percent), dtype=torch.float32)
    weather = torch.stack([temp_module, uv_dose, rh_module], dim=-1)  # (1, seq_len, 3)

    # Sensor: compute power using provided voltage/current and add a bit of noise.
    voltage_oc = torch.full((1,), float(voltage_v), dtype=torch.float32)
    current_sc = torch.full((1,), float(current_a), dtype=torch.float32)
    power_output = voltage_oc * current_sc * 0.75
    humidity_sensor = torch.full((1,), float(rh_percent), dtype=torch.float32)

    # Small randomness to simulate sensor noise until we wire real sensor simulation.
    weather = weather + torch.randn_like(weather) * 0.01
    sensor = torch.stack([voltage_oc, current_sc, power_output, humidity_sensor], dim=-1)
    sensor = sensor + torch.randn_like(sensor) * 0.02
    return weather, sensor


def _make_adi_gauge(value_01: float) -> None:
    value_01 = float(np.clip(value_01, 0.0, 1.0))
    label = "ADI (0-1)"
    if value_01 > 0.7:
        color = "red"
    elif value_01 > 0.5:
        color = "orange"
    else:
        color = "green"

    st.metric(label, f"{value_01:.3f}")
    # Progress-bar gauge (approximation of a dial gauge).
    st.progress(int(value_01 * 100), text=f"Severity: {color}")


def main() -> None:
    st.set_page_config(page_title="Solar Panel Health Monitor", layout="wide")
    st.title("Solar Panel Health Monitor")
    st.caption("Multimodal EL + physics + simulated sensors with ADI-based maintenance guidance.")
    tab1, tab2 = st.tabs(["EL Image Analysis", "Surface Inspection"])

    with tab1:
        default_lat = 26.22
        default_lon = 78.18

        with st.sidebar:
            st.header("Inputs")
            panel_file = st.file_uploader("Upload panel image", type=["jpg", "png", "jpeg"])

            location_lat, location_lon = st.columns(2)
            with location_lat:
                lat = st.number_input("Latitude", value=float(default_lat), format="%.4f")
            with location_lon:
                lon = st.number_input("Longitude", value=float(default_lon), format="%.4f")

            st.subheader("Sensor Readings")
            module_temp_c = st.slider("Module temperature (°C)", min_value=0.0, max_value=80.0, value=35.0, step=0.5)
            rh_percent = st.slider("Humidity (%, RH)", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            voltage_v = st.slider("Voltage (V, V_oc)", min_value=35.0, max_value=42.0, value=40.0, step=0.1)
            current_a = st.slider("Current (A, I_sc)", min_value=8.0, max_value=11.0, value=9.0, step=0.1)

            analyze = st.button("Analyze Panel")

        if not analyze:
            st.info("Upload an image and click 'Analyze Panel' to run prediction.")
        elif panel_file is None:
            st.error("Please upload a panel image (jpg/png).")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, adi = _load_model_and_adi(device)

            # Preprocess uploaded EL image.
            image_tensor = _preprocess_image_to_tensor(panel_file).to(device)  # (1,1,300,300)

            # Placeholder weather/sensor until we wire real data sources.
            seq_len = 24
            weather, sensor = _random_weather_sensor(
                seq_len=seq_len,
                module_temp_c=module_temp_c,
                rh_percent=rh_percent,
                voltage_v=voltage_v,
                current_a=current_a,
            )
            weather = weather.to(device)
            sensor = sensor.to(device)

            with torch.no_grad():
                mean_degradation, std_degradation, mean_fault_logits = model.mc_predict(
                    image=image_tensor, weather=weather, sensor=sensor, n_samples=50
                )
                physics_features = weather[:, -1, :]  # (1,3)
                adi_score = adi(model_preds=mean_degradation, physics_features=physics_features)

            fault_idx = int(mean_fault_logits.argmax(dim=1).item())
            fault_classes = getattr(model, "FAULT_CLASSES")
            fault_name = fault_classes[fault_idx] if 0 <= fault_idx < len(fault_classes) else str(fault_idx)
            adi_value = float(adi_score.squeeze(0).item())

            # Maintenance recommendation.
            if fault_name == "Severe Crack" or adi_value > 0.7:
                st.error("Immediate Maintenance Required")
            elif fault_name == "Moderate Crack" or adi_value > 0.5:
                st.warning("Schedule Maintenance Soon")
            else:
                st.success("Panel Healthy - No Action Needed")

            # Main panel display + results.
            left, right = st.columns([1, 2])
            with left:
                st.subheader("Uploaded Panel")
                st.image(panel_file, use_container_width=True)

            with right:
                st.subheader("Prediction Summary")
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.markdown("**Detected fault type**")
                    st.markdown(
                        f"<div style='font-size:34px; font-weight:700; line-height:1.2;'>{fault_name}</div>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    _make_adi_gauge(adi_value)
                with c3:
                    horizon = int(mean_degradation.shape[1])
                    year5 = mean_degradation[0, min(4, horizon - 1)].item()
                    st.metric("Predicted degradation @ Year 5", f"{year5:.3f}%")
                with c4:
                    horizon = int(mean_degradation.shape[1])
                    year10 = mean_degradation[0, min(9, horizon - 1)].item()
                    st.metric("Predicted degradation @ Year 10", f"{year10:.3f}%")

                st.subheader("Degradation Curve (mean +/- uncertainty)")
                horizon = int(mean_degradation.shape[1])
                years = np.arange(1, horizon + 1)

                mean_np = mean_degradation[0].detach().cpu().numpy()
                std_np = std_degradation[0].detach().cpu().numpy()
                mean_np = np.maximum.accumulate(np.abs(mean_np))
                std_np = np.abs(std_np)
                low = mean_np - std_np
                high = mean_np + std_np

                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(years, mean_np, color="royalblue", linewidth=2)
                ax.fill_between(years, low, high, color="royalblue", alpha=0.2)
                ax.set_title("Predicted degradation over time")
                ax.set_xlabel("Year")
                ax.set_ylabel("Degradation (%)")
                ax.grid(True, alpha=0.3)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            st.caption(
                "Footer: This demo uses PV degradation modeling components from your training pipeline "
                "(EL image encoder, physics LSTM encoder, sensor MLP encoder, and ADI-based stress amplification). "
                "Physics features are computed with `pvdeg` (NSRDB weather) and sensors are simulated; "
                "this app currently uses placeholder weather/sensor tensors until real sources are wired."
            )

    with tab2:
        surface_file = st.file_uploader(
            "Upload regular RGB photo of panel", type=["jpg", "png", "jpeg"], key="surface_rgb"
        )

        if surface_file is None:
            st.info("Upload a regular RGB photo of the panel to run surface inspection.")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = _load_fault_classifier(device)
            image_tensor = _preprocess_surface_image_to_tensor(surface_file).to(device)

            with torch.no_grad():
                logits = model(image_tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

            pred_idx = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            confidence = float(probs[pred_idx])

            st.markdown("**Predicted class**")
            st.markdown(
                f"<div style='font-size:34px; font-weight:700; line-height:1.2;'>{pred_class}</div>",
                unsafe_allow_html=True,
            )
            st.metric("Confidence", f"{confidence:.2%}")

            st.subheader("Sensor Inputs (electrical + environment)")
            module_temp_c = st.slider(
                "Module temperature (°C)",
                min_value=0.0,
                max_value=80.0,
                value=35.0,
                step=0.5,
            )
            rh_percent = st.slider(
                "Humidity (%, RH)",
                min_value=0.0,
                max_value=100.0,
                value=60.0,
                step=1.0,
            )
            voltage_v = st.slider("Voltage (V, V_oc)", min_value=35.0, max_value=42.0, value=40.0, step=0.1)
            current_a = st.slider("Current (A, I_sc)", min_value=8.0, max_value=11.0, value=9.0, step=0.1)

            # Base risk from fault type
            fault_base_risk = {
                "Clean": 0.0,
                "Dusty": 0.3,
                "Bird-Drop": 0.25,
                "Snow-Covered": 0.4,
                "Physical-Damage": 0.8,
                "Electrical-Damage": 0.9,
            }

            # Sensor risk factors
            voltage_risk = max(0.0, (40.0 - float(voltage_v)) / 40.0)  # drops as voltage rises
            current_risk = max(0.0, (9.0 - float(current_a)) / 9.0)  # drops as current rises
            temp_risk = max(0.0, (float(module_temp_c) - 25.0) / 50.0)  # rises with temperature
            humidity_risk = float(rh_percent) / 100.0  # rises with humidity

            # Combined risk score (0-1)
            sensor_risk = 0.3 * voltage_risk + 0.3 * current_risk + 0.2 * temp_risk + 0.2 * humidity_risk
            sensor_risk = max(0.0, min(1.0, float(sensor_risk)))

            combined_risk = 0.6 * float(fault_base_risk[pred_class]) + 0.4 * float(sensor_risk)
            combined_risk = max(0.0, min(1.0, float(combined_risk)))

            st.metric("Combined Risk Score", f"{combined_risk:.3f}")

            # Sensor health label
            if sensor_risk > 0.5:
                sensor_health = "Critical"
            elif sensor_risk > 0.3:
                sensor_health = "Warning"
            else:
                sensor_health = "Good"

            # Smart maintenance recommendations based on BOTH fault and sensor risk
            if pred_class in {"Physical-Damage", "Electrical-Damage"}:
                st.error("Immediate inspection required — structural/electrical damage detected")
            elif pred_class in {"Dusty", "Bird-Drop"} and sensor_risk > 0.4:
                st.warning("Clean panel AND inspect electrical system — abnormal readings detected")
            elif pred_class in {"Dusty", "Bird-Drop"} and sensor_risk <= 0.4:
                st.info("Cleaning required — electrical readings normal")
            elif pred_class == "Snow-Covered":
                st.warning("Clear snow from panel surface")
            elif pred_class == "Clean" and sensor_risk > 0.5:
                st.error("Panel surface clean but electrical readings critical — inspect wiring")
            elif pred_class == "Clean" and sensor_risk > 0.3:
                st.warning("Panel surface clean but electrical readings slightly abnormal")
            else:
                st.success("Panel healthy — no action needed")

            # Summary table (3 rows)
            if combined_risk > 0.7:
                combined_bucket = "High"
                combined_color = "#D32F2F"  # red
            elif combined_risk > 0.4:
                combined_bucket = "Moderate"
                combined_color = "#FB8C00"  # orange
            else:
                combined_bucket = "Low"
                combined_color = "#43A047"  # green

            table_html = f"""
            <table style="width:100%; border-collapse:collapse; font-size:14px;">
              <tr>
                <th style="text-align:left; padding:8px; border-bottom:1px solid #e0e0e0;">Detected fault</th>
                <th style="text-align:left; padding:8px; border-bottom:1px solid #e0e0e0;">Predicted class</th>
                <th style="text-align:left; padding:8px; border-bottom:1px solid #e0e0e0;">Confidence</th>
              </tr>
              <tr>
                <td style="padding:8px; border-bottom:1px solid #f0f0f0;">Detected fault</td>
                <td style="padding:8px; border-bottom:1px solid #f0f0f0;">{pred_class}</td>
                <td style="padding:8px; border-bottom:1px solid #f0f0f0;">{confidence:.2%}</td>
              </tr>
              <tr>
                <td style="padding:8px; border-bottom:1px solid #f0f0f0;">Sensor health</td>
                <td style="padding:8px; border-bottom:1px solid #f0f0f0;">{sensor_health}</td>
                <td style="padding:8px; border-bottom:1px solid #f0f0f0;"></td>
              </tr>
              <tr>
                <td style="padding:8px;">Combined risk</td>
                <td style="padding:8px; font-weight:700; color:{combined_color};">{combined_risk:.3f}</td>
                <td style="padding:8px; font-weight:700; color:{combined_color};">{combined_bucket}</td>
              </tr>
            </table>
            """
            st.markdown(table_html, unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(10, 4))
            colors = ["#1976D2" if name == pred_class else "#9E9E9E" for name in CLASS_NAMES]
            ax.bar(CLASS_NAMES, probs, color=colors)
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel("Probability")
            ax.set_title("Class probabilities (softmax)")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.3)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


if __name__ == "__main__":
    main()

