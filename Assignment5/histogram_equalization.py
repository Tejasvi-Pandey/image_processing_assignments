import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

h, w = gray.shape
L = 256

# Step 1: histogram (number of pixels for every gray level)
hist = np.zeros(L, dtype=np.float64)
for value in gray.flatten():
    hist[value] += 1

# Step 2: probability of each gray level
pdf = hist / (h * w)

# Step 3: cumulative distribution
cdf = np.zeros(L, dtype=np.float64)
cdf[0] = pdf[0]
for k in range(1, L):
    cdf[k] = cdf[k - 1] + pdf[k]

# Step 4: transformation s_k = (L - 1) * sum(p_r(r_j))
mapping = np.round((L - 1) * cdf).astype(np.uint8)

# Step 5: map every pixel to its new gray level
equalized = mapping[gray]

eq_hist = np.zeros(L, dtype=np.float64)
for value in equalized.flatten():
    eq_hist[value] += 1

print('Original  - min:', gray.min(), 'max:', gray.max(), 'std:', round(gray.std(), 2))
print('Equalized - min:', equalized.min(), 'max:', equalized.max(), 'std:', round(equalized.std(), 2))

fig, ax = plt.subplots(2, 3, figsize=(14, 8))
ax[0, 0].imshow(gray, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original Image')
ax[0, 1].bar(range(L), hist, width=1)
ax[0, 1].set_title('Original Histogram')
ax[0, 2].plot(cdf)
ax[0, 2].set_title('Original CDF')
ax[1, 0].imshow(equalized, cmap='gray', vmin=0, vmax=255)
ax[1, 0].set_title('Equalized Image')
ax[1, 1].bar(range(L), eq_hist, width=1)
ax[1, 1].set_title('Equalized Histogram')
ax[1, 2].plot(np.cumsum(eq_hist) / (h * w))
ax[1, 2].set_title('Equalized CDF')
ax[0, 0].axis('off')
ax[1, 0].axis('off')
plt.tight_layout()
plt.show()

cv2.imshow('Original Image', gray)
cv2.imshow('Histogram Equalized Image', equalized)
cv2.waitKey(0)
cv2.destroyAllWindows()
