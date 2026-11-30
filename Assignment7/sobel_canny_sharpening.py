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


def gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size), dtype=np.float64)
    center = size // 2
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def sobel(image):
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1],
                        [0, 0, 0],
                        [1, 2, 1]], dtype=np.float64)
    gx = convolve(image, sobel_x)
    gy = convolve(image, sobel_y)
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    return magnitude, angle


def canny(image, low, high):
    # 1. Smooth with Gaussian
    smooth = convolve(image, gaussian_kernel(5, 1.4))

    # 2. Gradient magnitude and direction
    magnitude, angle = sobel(smooth)

    # 3. Non-maximum suppression
    h, w = image.shape
    nms = np.zeros((h, w), dtype=np.float64)
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            a = angle[i, j]
            if a < 22.5 or a >= 157.5:
                n1, n2 = magnitude[i, j - 1], magnitude[i, j + 1]
            elif a < 67.5:
                n1, n2 = magnitude[i - 1, j + 1], magnitude[i + 1, j - 1]
            elif a < 112.5:
                n1, n2 = magnitude[i - 1, j], magnitude[i + 1, j]
            else:
                n1, n2 = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]
            if magnitude[i, j] >= n1 and magnitude[i, j] >= n2:
                nms[i, j] = magnitude[i, j]

    # 4. Double threshold
    strong = nms >= high
    weak = (nms >= low) & (nms < high)

    # 5. Edge tracking by hysteresis: keep weak pixels connected to strong ones
    edges = strong.copy()
    changed = True
    while changed:
        padded = np.pad(edges, 1)
        neighbour = np.zeros((h, w), dtype=bool)
        for di in range(3):
            for dj in range(3):
                neighbour |= padded[di:di+h, dj:dj+w]
        new_edges = edges | (weak & neighbour)
        changed = new_edges.sum() != edges.sum()
        edges = new_edges

    return (edges * 255).astype(np.uint8)


img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

k = float(input('Enter sharpening weight k (e.g. 0.3): '))
low = float(input('Enter Canny low threshold (e.g. 30): '))
high = float(input('Enter Canny high threshold (e.g. 80): '))

# Sobel based sharpening: add weighted gradient magnitude to the image
magnitude, _ = sobel(gray)
sobel_sharp = np.clip(gray + k * magnitude, 0, 255).astype(np.uint8)

# Canny based sharpening: boost only the pixels detected as edges by Canny
edges = canny(gray, low, high)
inbuilt_edges = cv2.Canny(gray, low, high)
canny_sharp = np.clip(gray + k * magnitude * (edges / 255), 0, 255).astype(np.uint8)

agreement = np.mean((edges > 0) == (inbuilt_edges > 0)) * 100
print('Edge pixels (manual Canny):', int((edges > 0).sum()))
print('Edge pixels (cv2.Canny):   ', int((inbuilt_edges > 0).sum()))
print('Pixel agreement with cv2.Canny: %.2f %%' % agreement)

mag_display = (255 * magnitude / magnitude.max()).astype(np.uint8)

cv2.imshow('Original Image', gray)
cv2.imshow('Sobel Gradient Magnitude', mag_display)
cv2.imshow('Sharpened using Sobel', sobel_sharp)
cv2.imshow('Canny Edges (manual)', edges)
cv2.imshow('Canny Edges (cv2.Canny)', inbuilt_edges)
cv2.imshow('Sharpened using Canny', canny_sharp)
cv2.waitKey(0)
cv2.destroyAllWindows()
