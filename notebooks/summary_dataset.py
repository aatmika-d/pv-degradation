from elpv_dataset.utils import load_dataset
import numpy as np

images, proba, types = load_dataset()

print('Total images:', len(images))
print('Image size:', images[0].shape)
print('Mono cells:', sum(1 for t in types if t=='mono'))
print('Poly cells:', sum(1 for t in types if t=='poly'))
print()
print('Defect distribution:')
unique, counts = np.unique(proba, return_counts=True)
labels = {0.0: 'Healthy', 0.333: 'Slightly defective', 0.667: 'Moderately defective', 1.0: 'Severely defective'}
for val, count in zip(unique, counts):
    label = next((l for k, l in labels.items() if abs(val - k) < 0.01), str(val))
    print(f'  {label} ({val:.2f}): {count} images')