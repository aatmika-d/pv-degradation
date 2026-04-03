from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, cast

import numpy as np
import pandas as pd


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _get_seed(config_path: str | Path) -> int:
    cfg = _read_yaml(config_path)
    training = cfg.get("training", {})
    if not isinstance(training, Mapping):
        raise ValueError("Expected `training` to be a mapping in configs/config.yaml")
    return int(training.get("seed", 42))


def simulate_sensors_from_physics(
    physics_df: pd.DataFrame,
    *,
    seed: int,
    noise_std_rh: float = 0.5,
) -> pd.DataFrame:
    """Simulate sensor readings from pvdeg physics features.

    Expected physics columns:
    - temp_module
    - uv_dose
    - rh_module
    """

    required_cols = {"temp_module", "uv_dose", "rh_module"}
    missing = required_cols - set(physics_df.columns)
    if missing:
        raise ValueError(f"Missing required physics columns: {sorted(missing)}")

    temp_module = physics_df["temp_module"].astype(float)
    uv_dose = physics_df["uv_dose"].astype(float)
    rh_module = physics_df["rh_module"].astype(float)

    # 1) voltage_oc
    # Starts at 40V at 25C and drops by 0.0023V per degree above 25C.
    delta_temp = (temp_module - 25.0).clip(lower=0.0)
    voltage_oc = 40.0 - 0.0023 * delta_temp

    # 2) current_sc
    # Scales linearly with UV dose change; use the first timestep as the baseline
    # so current_sc starts at 9.0A.
    uv0 = float(uv_dose.iloc[0])
    current_sc = 9.0 + (uv_dose - uv0)

    # 3) power_output
    fill_factor = 0.75
    power_output = voltage_oc * current_sc * fill_factor

    # 4) humidity_sensor
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std_rh, size=len(rh_module))
    humidity_sensor = rh_module + noise
    humidity_sensor = humidity_sensor.clip(lower=0.0, upper=100.0)

    return pd.DataFrame(
        {
            "voltage_oc": voltage_oc,
            "current_sc": current_sc,
            "power_output": power_output,
            "humidity_sensor": humidity_sensor,
        },
        index=physics_df.index,
    )


def simulate_sensor_data(
    *,
    physics_path: str | Path = "data/processed/pvdeg_features.csv",
    config_path: str | Path = "configs/config.yaml",
) -> pd.DataFrame:
    """Load pvdeg physics CSV and return simulated sensor CSV DataFrame."""

    seed = _get_seed(config_path)
    physics_df = pd.read_csv(physics_path)

    # If the physics CSV was saved with an index, prefer an existing index-like column.
    if "Unnamed: 0" in physics_df.columns:
        physics_df = physics_df.rename(columns={"Unnamed: 0": "__index"}).set_index("__index")

    return simulate_sensors_from_physics(physics_df, seed=seed)


def main() -> None:
    df = simulate_sensor_data()
    print(df.head(5))

    out_path = Path("data/processed/sensor_data.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=True)


if __name__ == "__main__":
    main()

