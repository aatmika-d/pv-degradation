import sys
sys.path.insert(0, '.')
import torch
print('1. torch ok')
from src.models.model import PVDegradationModel
print('2. model imported')
model = PVDegradationModel()
print('3. model created')
image = torch.randn(2, 1, 300, 300)
weather = torch.randn(2, 24, 3)
sensor = torch.randn(2, 4)
print('4. dummy data created')
out = model(image, weather, sensor)
print('5. forward pass ok:', out[0].shape, out[1].shape)
