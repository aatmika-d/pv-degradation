from elpv_dataset.utils import load_dataset
import matplotlib.pyplot as plt

images, proba, types = load_dataset()

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('ELPV Solar Cell Images', fontsize=14)

for i, ax in enumerate(axes.flat):
    ax.imshow(images[i], cmap='gray')
    ax.set_title(f'Defect: {proba[i]:.2f}\n{types[i]}')
    ax.axis('off')

plt.tight_layout()
plt.savefig('data/processed/sample_images.png')
plt.show()
print('Saved to data/processed/sample_images.png')