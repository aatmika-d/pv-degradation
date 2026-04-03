import sys
sys.path.insert(0, '.')

import torch

print("\n--- Testing Image Encoder ---")
from src.models.image_encoder import ImageEncoder
enc = ImageEncoder()
out = enc(torch.randn(4, 1, 300, 300))
print(f"✓ ImageEncoder: {tuple(out.shape)} (expected (4, 256))")

print("\n--- Testing Weather Encoder ---")
from src.models.weather_encoder import WeatherEncoder
enc = WeatherEncoder()
out = enc(torch.randn(4, 24, 3))
print(f"✓ WeatherEncoder: {tuple(out.shape)} (expected (4, 128))")

print("\n--- Testing Sensor Encoder ---")
from src.models.sensor_encoder import SensorEncoder
enc = SensorEncoder()
out = enc(torch.randn(4, 4))
print(f"✓ SensorEncoder: {tuple(out.shape)} (expected (4, 64))")

print("\n--- Testing Fusion ---")
from src.models.fusion import FusionModule
fusion = FusionModule()
img = torch.randn(4, 256)
weather = torch.randn(4, 128)
sensor = torch.randn(4, 64)
out = fusion(img, weather, sensor)
print(f"✓ FusionModule: {tuple(out.shape)} (expected (4, 256))")

print("\n--- Testing Full Model ---")
from src.models.model import PVDegradationModel
model = PVDegradationModel()
image = torch.randn(4, 1, 300, 300)
weather = torch.randn(4, 24, 3)
sensor = torch.randn(4, 4)
out = model(image, weather, sensor)
print(f"✓ Forward pass: {tuple(out.shape)} (expected (4, 10))")
mean, std = model.mc_predict(image, weather, sensor, n_samples=10)
print(f"✓ MC predict mean: {tuple(mean.shape)}")
print(f"✓ MC predict std:  {tuple(std.shape)}")

print("\n--- Testing ADI ---")
from src.models.adi import AdaptiveDegradationIndex
adi_module = AdaptiveDegradationIndex()
preds = torch.randn(4, 10)
physics = torch.tensor([
    [45.0, 500.0, 65.0],
    [60.0, 800.0, 80.0],
    [25.0, 100.0, 40.0],
    [55.0, 650.0, 70.0],
])
adi = adi_module(preds, physics)
print(f"✓ ADI output: {tuple(adi.shape)} (expected (4,))")
print(f"  ADI values: {adi.detach().numpy().round(3)}")
print(f"  All in [0,1]: {bool((adi >= 0).all() and (adi <= 1).all())}")
print("\nDone!")