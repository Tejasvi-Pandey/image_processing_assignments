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
padded = np.pad(gray.astype(np.int32), 1, mode='edge')
center = padded[1:h+1, 1:w+1]

# 8 neighbours taken clockwise starting from the top-left pixel,
# each one gets a weight 2^0 ... 2^7
neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
              (1, 1), (1, 0), (1, -1), (0, -1)]

lbp = np.zeros((h, w), dtype=np.int32)
for bit, (di, dj) in enumerate(neighbours):
    neighbour = padded[1+di:h+1+di, 1+dj:w+1+dj]
    # s(x) = 1 if neighbour >= centre else 0
    lbp += (neighbour >= center).astype(np.int32) << bit

lbp = lbp.astype(np.uint8)

# Show the computation for one 3x3 block
i, j = h // 2, w // 2
block = gray[i-1:i+2, j-1:j+2]
print('Example 3x3 block at (%d, %d):' % (i, j))
print(block)
binary = ''.join(str(int(gray[i+di, j+dj] >= gray[i, j])) for di, dj in neighbours)
print('Binary pattern (bit0 -> bit7):', binary)
print('LBP value:', lbp[i, j])

# LBP histogram is the texture feature vector (256 bins)
hist = np.zeros(256, dtype=np.float64)
for value in lbp.flatten():
    hist[value] += 1
hist = hist / hist.sum()

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
ax[0].imshow(gray, cmap='gray')
ax[0].set_title('Original Image')
ax[1].imshow(lbp, cmap='gray')
ax[1].set_title('LBP Image')
ax[2].bar(range(256), hist, width=1)
ax[2].set_title('LBP Histogram (feature vector)')
ax[0].axis('off')
ax[1].axis('off')
plt.tight_layout()
plt.show()

cv2.imshow('Original Image', gray)
cv2.imshow('LBP Image', lbp)
cv2.waitKey(0)
cv2.destroyAllWindows()
