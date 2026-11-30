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

L = 256

# Step 1: normalized histogram p_i
hist = np.zeros(L, dtype=np.float64)
for value in gray.flatten():
    hist[value] += 1
p = hist / gray.size

# Step 2: cumulative sums P1(k) and cumulative means m(k)
P1 = np.zeros(L)
m = np.zeros(L)
P1[0] = p[0]
for k in range(1, L):
    P1[k] = P1[k - 1] + p[k]
    m[k] = m[k - 1] + k * p[k]

# Step 3: global mean
mG = m[L - 1]

# Step 4: between-class variance sigma_B^2(k) = (mG P1 - m)^2 / (P1 (1 - P1))
sigma_b = np.zeros(L)
for k in range(L):
    if 0 < P1[k] < 1:
        sigma_b[k] = (mG * P1[k] - m[k]) ** 2 / (P1[k] * (1 - P1[k]))

# Step 5: Otsu threshold k* maximizes sigma_B^2 (average if several maxima)
k_star = int(np.round(np.mean(np.where(sigma_b == sigma_b.max())[0])))

# Separability measure eta = sigma_B^2 / sigma_G^2
sigma_g = np.sum(((np.arange(L) - mG) ** 2) * p)
eta = sigma_b[k_star] / sigma_g

segmented = np.where(gray > k_star, 255, 0).astype(np.uint8)

inbuilt_t, inbuilt = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

print('Otsu threshold (manual)       :', k_star)
print('Otsu threshold (cv2.threshold):', int(inbuilt_t))
print('Separability measure eta      : %.4f' % eta)

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
ax[0].imshow(gray, cmap='gray')
ax[0].set_title('Original Image')
ax[1].bar(range(L), hist, width=1)
ax[1].axvline(k_star, color='r', label='k* = %d' % k_star)
ax[1].set_title('Histogram')
ax[1].legend()
ax[2].plot(sigma_b)
ax[2].axvline(k_star, color='r')
ax[2].set_title('Between-class variance')
ax[3].imshow(segmented, cmap='gray')
ax[3].set_title('Otsu Segmentation (T = %d)' % k_star)
ax[0].axis('off')
ax[3].axis('off')
plt.tight_layout()
plt.show()

cv2.imshow('Original Image', gray)
cv2.imshow('Otsu Thresholded Image', segmented)
cv2.imshow('Otsu Thresholded Image (cv2)', inbuilt)
cv2.waitKey(0)
cv2.destroyAllWindows()
