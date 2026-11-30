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

# Laplacian kernels (centre coefficient negative)
laplacian_4 = np.array([[0, 1, 0],
                        [1, -4, 1],
                        [0, 1, 0]], dtype=np.float64)

laplacian_8 = np.array([[1, 1, 1],
                        [1, -8, 1],
                        [1, 1, 1]], dtype=np.float64)

c = float(input('Enter sharpening strength c (e.g. 1): '))

lap4 = convolve(gray, laplacian_4)
lap8 = convolve(gray, laplacian_8)

# Since the centre coefficient is negative: g(x, y) = f(x, y) - c * Laplacian
sharp4 = np.clip(gray - c * lap4, 0, 255).astype(np.uint8)
sharp8 = np.clip(gray - c * lap8, 0, 255).astype(np.uint8)

# Scaled Laplacian for display
lap_display = np.abs(lap8)
lap_display = (255 * lap_display / lap_display.max()).astype(np.uint8)

cv2.imshow('Original Image', gray)
cv2.imshow('Laplacian (scaled)', lap_display)
cv2.imshow('Sharpened - 4 neighbour Laplacian', sharp4)
cv2.imshow('Sharpened - 8 neighbour Laplacian', sharp8)
cv2.waitKey(0)
cv2.destroyAllWindows()
