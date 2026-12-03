import cv2
import matplotlib.pyplot as plt

img = cv2.imread('images.jpeg')

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

h, w = rgb.shape[:2]

resized = cv2.resize(rgb, (300, 300), interpolation=cv2.INTER_LINEAR)

cropped = rgb[
    h // 4: 3 * h // 4,
    w // 4: 3 * w // 4
]

M = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 1.0)
rotated = cv2.warpAffine(rgb, M, (w, h))

_, binary = cv2.threshold(
    gray, 127, 255, cv2.THRESH_BINARY
)

images = [
    rgb, gray, hsv, lab,
    resized, cropped, rotated, binary
]

titles = [
    'Original (RGB)',
    'Grayscale',
    'HSV',
    'LAB',
    'Resized 300x300',
    'Cropped',
    'Rotated 45 deg',
    'Binary T=127'
]

plt.figure(figsize=(14, 7))

for i, (im, t) in enumerate(zip(images, titles), 1):
    plt.subplot(2, 4, i)
    plt.imshow(im, cmap='gray' if im.ndim == 2 else None)
    plt.title(t)
    plt.axis('off')

print('Original shape:', img.shape)
print('Resized shape :', resized.shape)
print('Cropped shape :', cropped.shape)


plt.tight_layout()
plt.show()