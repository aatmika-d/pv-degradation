from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, cast

import pandas as pd

import pvdeg


@dataclass(frozen=True)
class LocationConfig:
    """Geospatial location used to compute physics-informed features."""

    latitude: float
    longitude: float


@dataclass(frozen=True)
class NrelConfig:
    """NREL NSRDB access configuration."""

    api_key: str
    email: str | None = None


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    import yaml

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {p.as_posix()}, got {type(data).__name__}")
    return cast(Mapping[str, Any], data)


def _load_config(config_path: str | Path) -> tuple[LocationConfig, NrelConfig]:
    cfg = _read_yaml(config_path)

    location = cfg.get("location", {})
    if not isinstance(location, Mapping):
        raise ValueError("Expected `location` to be a mapping in configs/config.yaml")
    lat = float(location["lat"])
    lon = float(location["lon"])

    api_keys = cfg.get("api_keys", {})
    if not isinstance(api_keys, Mapping):
        raise ValueError("Expected `api_keys` to be a mapping in configs/config.yaml")
    api_key = str(api_keys["nrel"])
    email = cast(str | None, api_keys.get("email"))

    return LocationConfig(latitude=lat, longitude=lon), NrelConfig(api_key=api_key, email=email)


def fetch_pvgis_weather(
    *,
    location: LocationConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch PVGIS weather for a single (lat, lon) using pvdeg."""

    weather_df, meta_df = pvdeg.weather.get(
        database="PVGIS",
        id=(location.latitude, location.longitude),
    )

    if isinstance(meta_df, pd.DataFrame):
        meta = meta_df.iloc[0].to_dict()
    elif isinstance(meta_df, Mapping):
        meta = dict(meta_df)
    else:
        meta = {"meta": meta_df}

    return cast(pd.DataFrame, weather_df), cast(dict[str, Any], meta)


def compute_pvdeg_features(config_path: str | Path = "configs/config.yaml") -> pd.DataFrame:
    """Compute physics features (module temp, UV dose, module RH) from NSRDB weather."""

    location, nrel = _load_config(config_path)
    weather_df, meta = fetch_pvgis_weather(location=location)

    temp_module = pvdeg.temperature.module(weather_df=weather_df, meta=meta)

    poa = pvdeg.spectral.poa_irradiance(weather_df=weather_df, meta=meta)
    if isinstance(poa, pd.DataFrame):
        uv_dose = poa.iloc[:, 0].cumsum() / 1000.0
    else:
        uv_dose = pd.Series(poa).cumsum() / 1000.0

    rh_module_fn = getattr(pvdeg.humidity, "module_RH", None)
    if rh_module_fn is None:
        # Newer pvdeg versions expose module humidity as pvdeg.humidity.module(...)
        rh_module_fn = getattr(pvdeg.humidity, "module", None)
    if rh_module_fn is None:
        raise AttributeError("Neither pvdeg.humidity.module_RH() nor pvdeg.humidity.module() found in installed pvdeg")
    rh_module_out = rh_module_fn(
    weather_df=weather_df,
    meta=meta,
    temp_module=temp_module,
    backsheet_thickness=0.3,
    back_encap_thickness=0.46,
    backsheet='W017',
    encapsulant='W001'
)

    if isinstance(rh_module_out, tuple):
        rh_module = rh_module_out[2].iloc[:, 0]
    elif isinstance(rh_module_out, pd.DataFrame):
        rh_module = rh_module_out.iloc[:, 0]
    else:
        rh_module = cast(pd.Series, rh_module_out)

    features = pd.DataFrame(
        {
            "temp_module": pd.Series(temp_module, index=weather_df.index),
            "uv_dose": pd.Series(uv_dose, index=weather_df.index),
            "rh_module": pd.Series(rh_module, index=weather_df.index),
        }
    )
    return features


def main() -> None:
    df = compute_pvdeg_features("configs/config.yaml")
    print(df.head(5))

    out_path = Path("data/processed/pvdeg_features.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=True)


if __name__ == "__main__":
    main()

