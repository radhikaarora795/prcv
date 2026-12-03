import cv2
import numpy as np
import matplotlib.pyplot as plt

img=cv2.imread("images.jpeg")
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

ret,binary=cv2.threshold(gray,127,255,cv2.THRESH_BINARY)

kernel=np.array([
    [1,1,1],
    [1,1,1],
    [1,1,1]
])

dil=cv2.dilate(binary,kernel)
ero=cv2.erode(binary,kernel)
open=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
closing=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)

gdil=cv2.dilate(gray,kernel)
gero=cv2.erode(gray,kernel)
gopen=cv2.morphologyEx(gray,cv2.MORPH_OPEN,kernel)
gclosing=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,kernel)

images=[binary,dil,ero,open,closing,gray,gdil,gero,gopen,gclosing]
titles=["Binary","Dilation","Erosion","Opening","Closing","G Binary","G Dilation","G Erosion","G Opening","G Closing"]

plt.figure()

for i in range(0,len(images)):
    plt.subplot(2,5,i+1)
    plt.imshow(images[i],cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.show()