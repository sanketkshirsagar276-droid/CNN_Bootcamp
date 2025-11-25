import numpy as np
import cv2

input = cv2.imread(r"C:\Users\Sanket kshirsagar\OneDrive\Desktop\Training\happy\web3-happy-people-outside-smile-sun-nature-eduardo-dutra-620.jpg")

cv2.imshow('input', input)
cv2.waitKey()
cv2.destroyAllWindows()
# Shape gives the dimensions of the image array
# The 2D dimensions are 830 pixels in high bv 1245 pixels wide.
# The '3L' means that there are 3 other components (RGB) that make up this image.

#print('Height of Image:', int(input1.shape[0]), 'pixels')
#print('Width of Image: ', int(input1.shape[1]), 'pixels')

# How do we save images we edit in OpenCV?
cv2.imwrite('output.jpg', input)
cv2.imwrite('output.png', input)
