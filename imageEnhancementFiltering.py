import cv2
import numpy as np
import matplotlib.pyplot as plt

img=cv2.imread("images.jpeg")
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

noisy=gray.copy()
rng=np.random.default_rng(0)
mask=rng.random(gray.shape)
noisy[mask < 0.025]=0
noisy[mask > 0.975]=255

mean=cv2.blur(noisy,(5,5))
gauss=cv2.GaussianBlur(noisy,(5,5),1)
median=cv2.medianBlur(noisy,5)

sobelx=cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
sobely=cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)
sobel=cv2.magnitude(sobelx,sobely)
sobel=cv2.convertScaleAbs(sobel)

laplace=cv2.Laplacian(gray,cv2.CV_64F)
laplace=cv2.convertScaleAbs(laplace)

images=[gray,noisy,mean,gauss,median,sobel,laplace]
titles=["original","salt & pepper noise","mean filter","gaussian filter","median filter","sobel","laplacian"]

plt.figure()

for i in range(0,7):
    plt.subplot(2,4,i+1)
    plt.imshow(images[i],cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.show()