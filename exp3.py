
import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('images.jpeg', cv2.IMREAD_GRAYSCALE)

# add salt-and-pepper noise (5% of pixels)
noisy = gray.copy()
rng = np.random.default_rng(0)
mask = rng.random(gray.shape)
noisy[mask < 0.025] = 0
noisy[mask > 0.975] = 255

mean_f = cv2.blur(noisy, (5, 5))
gauss_f = cv2.GaussianBlur(noisy, (5, 5), 1)
median_f = cv2.medianBlur(noisy, 5)

sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.convertScaleAbs(np.sqrt(sobelx ** 2 + sobely ** 2))
laplacian = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))

def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

for name, im in [('Noisy', noisy), ('Mean', mean_f),
                 ('Gaussian', gauss_f), ('Median', median_f)]:
    print(f'PSNR {name:9s}: {psnr(gray, im):.2f} dB')

images = [gray, noisy, mean_f, gauss_f, median_f, sobel, laplacian]
titles = ['Original', 'Salt & Pepper', 'Mean 5x5', 'Gaussian 5x5',
          'Median 5x5', 'Sobel', 'Laplacian']

plt.figure(figsize=(14, 7))

for i, (im, t) in enumerate(zip(images, titles), 1):
    plt.subplot(2, 4, i)
    plt.imshow(im, cmap='gray')
    plt.title(t)
    plt.axis('off')

plt.tight_layout()
plt.show()
