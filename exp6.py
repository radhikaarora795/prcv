import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('images.jpeg')
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Otsu thresholding
t, otsu = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)
print('Otsu threshold =', t)

# 2. K-means segmentation (K = 4)
pixels = rgb.reshape(-1, 3).astype(np.float32)

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    20,
    1.0
)

_, labels, centers = cv2.kmeans(
    pixels, 4, None, criteria, 5, cv2.KMEANS_PP_CENTERS
)

segmented = centers.astype(np.uint8)[labels.flatten()].reshape(rgb.shape)

# 3. Canny edges and contours
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
edges = cv2.Canny(blur, 100, 200)

contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

contour_img = rgb.copy()
cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)

print('Number of contours found:', len(contours))

images = [rgb, otsu, segmented, edges, contour_img]
titles = ['Original', 'Otsu', 'K-means (K=4)', 'Canny edges', 'Contours']

plt.figure(figsize=(15, 4))

for i, (im, t) in enumerate(zip(images, titles), 1):
    plt.subplot(1, 5, i)
    plt.imshow(im, cmap='gray' if im.ndim == 2 else None)
    plt.title(t)
    plt.axis('off')

plt.tight_layout()
plt.show()