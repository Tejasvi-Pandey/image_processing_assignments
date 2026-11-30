import cv2
import numpy as np
import matplotlib.pyplot as plt


def to_gray(img):
    B = img[:, :, 0].astype(np.float64)
    G = img[:, :, 1].astype(np.float64)
    R = img[:, :, 2].astype(np.float64)
    return ((R + G + B) / 3).astype(np.uint8)


def histogram(image):
    hist = np.zeros(256, dtype=np.float64)
    for value in image.flatten():
        hist[value] += 1
    return hist


def equalization_mapping(image):
    # s = T(r) = (L - 1) * CDF(r)
    pdf = histogram(image) / image.size
    cdf = np.zeros(256, dtype=np.float64)
    cdf[0] = pdf[0]
    for k in range(1, 256):
        cdf[k] = cdf[k - 1] + pdf[k]
    return np.round(255 * cdf).astype(np.int64)


img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

ref = cv2.imread('images/reference_image.png')
if ref is None:
    ref = cv2.imread('../images/reference_image.png')

source = to_gray(img)
reference = to_gray(ref)

# Step 1: equalize the input image -> s = T(r)
T = equalization_mapping(source)

# Step 2: equalize the reference image -> v = G(z)
G = equalization_mapping(reference)

# Step 3: for every s find the z for which G(z) is closest to s, i.e. z = G^-1(s)
inverse_G = np.zeros(256, dtype=np.uint8)
for s in range(256):
    inverse_G[s] = np.argmin(np.abs(G - s))

# Step 4: final mapping r -> z = G^-1(T(r))
mapping = inverse_G[T]
matched = mapping[source].astype(np.uint8)

fig, ax = plt.subplots(2, 3, figsize=(14, 8))
ax[0, 0].imshow(source, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Input Image')
ax[0, 1].imshow(reference, cmap='gray', vmin=0, vmax=255)
ax[0, 1].set_title('Reference Image')
ax[0, 2].imshow(matched, cmap='gray', vmin=0, vmax=255)
ax[0, 2].set_title('Histogram Matched Image')
ax[1, 0].bar(range(256), histogram(source), width=1)
ax[1, 0].set_title('Input Histogram')
ax[1, 1].bar(range(256), histogram(reference), width=1)
ax[1, 1].set_title('Reference Histogram')
ax[1, 2].bar(range(256), histogram(matched), width=1)
ax[1, 2].set_title('Matched Histogram')
for a in ax[0]:
    a.axis('off')
plt.tight_layout()
plt.show()

# CDF comparison: matched CDF should follow the reference CDF
plt.figure(figsize=(7, 4))
plt.plot(np.cumsum(histogram(source)) / source.size, label='Input')
plt.plot(np.cumsum(histogram(reference)) / reference.size, label='Reference')
plt.plot(np.cumsum(histogram(matched)) / matched.size, '--', label='Matched')
plt.title('Cumulative Distribution Functions')
plt.legend()
plt.show()

cv2.imshow('Input Image', source)
cv2.imshow('Reference Image', reference)
cv2.imshow('Histogram Matched Image', matched)
cv2.waitKey(0)
cv2.destroyAllWindows()
