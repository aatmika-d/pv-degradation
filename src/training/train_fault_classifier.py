import os
import sys
from typing import Optional, Sequence, Tuple

import timm
import torch
import wandb
from torch import Tensor, nn
from torch.optim import Adam
from torch.utils.data import DataLoader

sys.path.insert(0, ".")

from src.data.fault_loader import get_fault_dataloaders


CLASS_NAMES = [
    "Clean",
    "Dusty",
    "Bird-Drop",
    "Snow-Covered",
    "Physical-Damage",
    "Electrical-Damage",
]


def _resolve_dataloaders(
    data_dir: str,
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    loaders = get_fault_dataloaders(data_dir=data_dir)
    if isinstance(loaders, tuple):
        if len(loaders) == 3:
            return loaders[0], loaders[1], loaders[2]
        if len(loaders) == 2:
            return loaders[0], loaders[1], None
    return loaders, None, None


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    n_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        n_samples += batch_size

    return running_loss / max(n_samples, 1)


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    loader: Optional[DataLoader],
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    if loader is None:
        return float("inf"), 0.0

    model.eval()
    running_loss = 0.0
    correct = 0
    n_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        n_samples += batch_size

    avg_loss = running_loss / max(n_samples, 1)
    accuracy = correct / max(n_samples, 1)
    return avg_loss, accuracy


def main() -> None:
    data_dir = "data/raw/solar_faults/"
    epochs = 30
    lr = 1e-4
    checkpoint_path = "checkpoints/fault_classifier.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    train_loader, val_loader, _ = _resolve_dataloaders(data_dir=data_dir)

    model = timm.create_model(
        "efficientnet_b2",
        pretrained=True,
        num_classes=6,
        in_chans=3,
    ).to(device)

    class_weights: Sequence[float] = [194, 191, 193, 124, 70, 104]
    weight_tensor: Tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = Adam(model.parameters(), lr=lr)

    wandb.init(
        project="pv-degradation",
        name="fault-classifier-efficientnet-b2",
        config={
            "model": "efficientnet_b2",
            "pretrained": True,
            "num_classes": 6,
            "epochs": epochs,
            "learning_rate": lr,
            "class_names": CLASS_NAMES,
            "class_weights": list(class_weights),
            "data_dir": data_dir,
        },
    )

    best_val_loss = float("inf")
    best_train_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)

        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
            }
        )

        if epoch % 5 == 0:
            if val_loader is not None:
                print(
                    f"Epoch [{epoch}/{epochs}] - "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
                )
            else:
                print(f"Epoch [{epoch}/{epochs}] - Train Loss: {train_loss:.4f}")

        score = val_loss if val_loader is not None else train_loss
        if score < (best_val_loss if val_loader is not None else best_train_loss):
            if val_loader is not None:
                best_val_loss = val_loss
            else:
                best_train_loss = train_loss
            torch.save(model.state_dict(), checkpoint_path)

    wandb.finish()
    print(f"Best model saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
