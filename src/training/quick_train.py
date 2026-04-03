import sys
sys.path.insert(0, '.')

import torch
import torch.nn as nn
from src.models.model import PVDegradationModel
from src.models.adi import AdaptiveDegradationIndex
from src.data.image_loader import get_elpv_dataloaders
from src.data.weather_loader import get_weather_dataloader
from src.data.sensor_loader import get_sensor_dataloader
import pathlib

print("Loading model...")
device = torch.device("cpu")
model = PVDegradationModel().to(device)
adi = AdaptiveDegradationIndex().to(device)
optimizer = torch.optim.Adam(
    list(model.parameters()) + list(adi.parameters()), lr=1e-4
)
mse_loss_fn = nn.MSELoss()
# Class weights to handle imbalance
# Order: Healthy, Minor Crack, Moderate Crack, Severe Crack, Dusty, Clean
class_counts = torch.tensor([1508.0, 295.0, 106.0, 715.0, 191.0, 194.0])
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum()
class_weights = class_weights.to(device)
ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

print("Loading data...")
train_loader, _ = get_elpv_dataloaders()
weather_loader = get_weather_dataloader(shuffle=False)
sensor_loader = get_sensor_dataloader(shuffle=False)

print("Starting training...")
for epoch in range(20):
    epoch_loss = 0.0
    weather_iter = iter(weather_loader)
    sensor_iter = iter(sensor_loader)

    for i, (image, labels) in enumerate(train_loader):
        if i >= 50:
            break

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

        # match batch sizes
        b = min(image.shape[0], weather.shape[0], sensor.shape[0])
        image = image[:b].to(device)
        labels = labels[:b].to(device).float().squeeze()
        weather = weather[:b].to(device).float()
        sensor = sensor[:b].to(device).float()

        degradation_preds, fault_logits = model(image, weather, sensor)
        degradation_preds = torch.cumsum(torch.relu(degradation_preds), dim=1) * 0.5

        anchors = torch.tensor([0.0, 0.33, 0.67, 1.0])
        fault_labels = (
            labels.unsqueeze(1) - anchors.unsqueeze(0)
        ).abs().argmin(dim=1)

        mse_loss = mse_loss_fn(
            degradation_preds,
            labels.unsqueeze(1).expand_as(degradation_preds)
        )
        fault_loss = ce_loss_fn(fault_logits, fault_labels)
        physics = weather[:, -1, :]
        adi_out = adi(degradation_preds, physics)
        loss = mse_loss + 0.5 * fault_loss + adi_out.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

        if i % 10 == 0:
            print(f"  Epoch {epoch+1} batch {i} loss={loss.item():.4f}")

    print(f"Epoch {epoch+1}/20 done | avg loss={epoch_loss/50:.4f}")

pathlib.Path("checkpoints").mkdir(exist_ok=True)
torch.save({
    "model_state_dict": model.state_dict(),
    "adi_state_dict": adi.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epoch": 19,
    "best_loss": epoch_loss/50
}, "checkpoints/best_model.pt")
print("Saved to checkpoints/best_model.pt")