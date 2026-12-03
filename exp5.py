import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('images.jpeg', cv2.IMREAD_GRAYSCALE)

_, binary = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Add small noise: white specks and black holes
rng = np.random.default_rng(1)
noisy = binary.copy()
r = rng.random(binary.shape)

noisy[r < 0.01] = 255
noisy[r > 0.99] = 0

se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def morph_all(img):
    return [
        img,
        cv2.erode(img, se),
        cv2.dilate(img, se),
        cv2.morphologyEx(img, cv2.MORPH_OPEN, se),
        cv2.morphologyEx(img, cv2.MORPH_CLOSE, se)
    ]


titles = ['Input', 'Erosion', 'Dilation', 'Opening', 'Closing']

rows = [
    ('Binary', morph_all(noisy)),
    ('Grayscale', morph_all(gray))
]

plt.figure(figsize=(15, 6))

for r_i, (name, imgs) in enumerate(rows):
    for c_i, (im, t) in enumerate(zip(imgs, titles)):
        plt.subplot(2, 5, r_i * 5 + c_i + 1)
        plt.imshow(im, cmap='gray')
        plt.title(f'{name}: {t}')
        plt.axis('off')

plt.tight_layout()
plt.show()