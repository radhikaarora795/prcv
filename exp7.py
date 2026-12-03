import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

gray = cv2.imread('images.jpeg', cv2.IMREAD_GRAYSCALE)
gray = cv2.resize(gray, (256, 256))

# ---- HOG ----
features, hog_img = hog(
    gray,
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    visualize=True
)

hog_img = exposure.rescale_intensity(hog_img, in_range=(0, 10))
print('HOG feature vector length:', features.shape[0])

# ---- SIFT ----
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)

print('SIFT keypoints detected:', len(keypoints))
print('SIFT descriptor shape:', descriptors.shape if descriptors is not None else None)

kp_img = cv2.drawKeypoints(
    gray,
    keypoints,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap='gray')
plt.title('Input')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(hog_img, cmap='gray')
plt.title('HOG')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(kp_img, cmap='gray')
plt.title('SIFT Keypoints')
plt.axis('off')

plt.tight_layout()
plt.show()