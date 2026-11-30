import cv2
import numpy as np


def convolve(image, kernel):
    # Manual 2D convolution with replicate padding
    size = kernel.shape[0]
    pad = size // 2
    h, w = image.shape
    padded = np.pad(image.astype(np.float64), pad, mode='edge')
    output = np.zeros((h, w), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            output += kernel[i, j] * padded[i:i+h, j:j+w]
    return output


img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

# Gaussian filter of size 5x5 and sigma = 3
size = 5
sigma = 3
kernel = np.zeros((size, size), dtype=np.float64)
center = size // 2
for i in range(size):
    for j in range(size):
        x = i - center
        y = j - center
        kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))
kernel = kernel / kernel.sum()

print('Gaussian kernel (5x5, sigma=3):')
print(np.round(kernel, 4))

k = float(input('Enter weight k (1 = unsharp masking, >1 = highboost): '))

# Step 1: blur the image
blurred = convolve(gray, kernel)

# Step 2: mask = original - blurred
mask = gray.astype(np.float64) - blurred

# Step 3: add weighted mask back to the original
sharpened = np.clip(gray + k * mask, 0, 255).astype(np.uint8)

mask_display = np.clip(mask * 4 + 128, 0, 255).astype(np.uint8)

cv2.imshow('Original Image', gray)
cv2.imshow('Blurred Image (Gaussian 5x5, sigma=3)', blurred.astype(np.uint8))
cv2.imshow('Unsharp Mask (scaled)', mask_display)
cv2.imshow('Sharpened Image', sharpened)
cv2.waitKey(0)
cv2.destroyAllWindows()
