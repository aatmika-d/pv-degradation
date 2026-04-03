import sys
sys.path.insert(0, '.')
from elpv_dataset.utils import load_dataset
from PIL import Image
import numpy as np
import pathlib

images, proba, types = load_dataset()
pathlib.Path("data/test_panels").mkdir(exist_ok=True)

# Save one of each type
for label, name in [(0.0, "healthy"), (0.33, "minor_crack"), (0.67, "moderate_crack"), (1.0, "severe_crack")]:
    idx = next(i for i, p in enumerate(proba) if abs(p - label) < 0.01)
    img = Image.fromarray(images[idx])
    img.save(f"data/test_panels/{name}.png")
    print(f"Saved {name}.png (index {idx})")