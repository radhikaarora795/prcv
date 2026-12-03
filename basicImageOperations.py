import cv2
from matplotlib.colors import rgb2hex
import matplotlib.pyplot as plt

img=cv2.imread("images.jpeg")
rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
hsv=cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV)
lab=cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB)

resized=cv2.resize(rgb,(300,300))

h,w=rgb.shape[:2]
cropped=rgb[h//4:3*h//4,w//4:3*w//4]

matrix=cv2.getRotationMatrix2D((w//2,h//2),45,1)
rotated=cv2.warpAffine(rgb,matrix,(w,h))

ret,threshold=cv2.threshold(gray,127,255,cv2.THRESH_BINARY)

images=[rgb,gray,hsv,lab,resized,cropped,rotated,threshold]
titles=["rgb","grayscale","hsv","lab","resized","cropped","rotated","binary thresholding"]

plt.figure()

for i in range(0,8):
    plt.subplot(2,4,i+1)
    if(i == 1 or i == 7):
        plt.imshow(images[i],cmap="gray")
    else:
        plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis("off")

plt.show()