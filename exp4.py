import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('images.jpeg', cv2.IMREAD_GRAYSCALE)

# Make a low-contrast version (squeeze intensities into 80..160)
low = (gray.astype(np.float32) * (80 / 255) + 80).astype(np.uint8)

hist = cv2.calcHist([low], [0], None, [256], [0, 256]).ravel()

# Manual equalization
cdf = hist.cumsum()
cdf_min = cdf[cdf > 0].min()
N = low.size

lut = np.round(
    (cdf - cdf_min) / (N - cdf_min) * 255
).clip(0, 255).astype(np.uint8)

manual_eq = lut[low]

# Built-in equalization
builtin_eq = cv2.equalizeHist(low)

print(
    'Max difference manual vs built-in:',
    int(np.abs(manual_eq.astype(int) - builtin_eq.astype(int)).max())
)

fig, ax = plt.subplots(2, 3, figsize=(14, 7))

for col, (im, t) in enumerate([
    (low, 'Low contrast'),
    (manual_eq, 'Equalized (manual)'),
    (builtin_eq, 'Equalized (OpenCV)')
]):
    ax[0, col].imshow(im, cmap='gray', vmin=0, vmax=255)
    ax[0, col].set_title(t)
    ax[0, col].axis('off')

    ax[1, col].hist(im.ravel(), bins=256, range=(0, 256), color='gray')
    ax[1, col].set_title('Histogram')

plt.tight_layout()
plt.show()