import cv2
import numpy as np
import matplotlib.pyplot as plt


def windows(image, size):
    # Returns every pixel's neighbourhood stacked along the last axis: shape (h, w, size*size)
    pad = size // 2
    h, w = image.shape
    padded = np.pad(image.astype(np.float64), pad, mode='edge')
    stack = []
    for i in range(size):
        for j in range(size):
            stack.append(padded[i:i+h, j:j+w])
    return np.stack(stack, axis=-1)


def offsets(size):
    c = size // 2
    return [(i - c, j - c) for i in range(size) for j in range(size)]


# (a) Wiener filter (adaptive, same as MATLAB wiener2)
#     f = mean + (var - noise_var) / var * (g - mean)
def wiener_filter(image, size):
    win = windows(image, size)
    local_mean = win.mean(axis=-1)
    local_var = win.var(axis=-1)
    noise_var = local_var.mean()          # noise variance estimated as mean of local variances
    gain = np.maximum(local_var - noise_var, 0) / np.maximum(local_var, noise_var)
    return local_mean + gain * (image - local_mean)


# (b) Median filter
def median_filter(image, size):
    return np.median(windows(image, size), axis=-1)


# (c) Gaussian filter
def gaussian_filter(image, size, sigma):
    weights = np.array([np.exp(-(x*x + y*y) / (2 * sigma * sigma)) for x, y in offsets(size)])
    weights = weights / weights.sum()
    return np.sum(windows(image, size) * weights, axis=-1)


# (d) Bilateral filter: spatial Gaussian * range (intensity) Gaussian
def bilateral_filter(image, size, sigma_s, sigma_r):
    win = windows(image, size)
    spatial = np.array([np.exp(-(x*x + y*y) / (2 * sigma_s * sigma_s)) for x, y in offsets(size)])
    diff = win - image.astype(np.float64)[:, :, None]
    weights = spatial * np.exp(-(diff * diff) / (2 * sigma_r * sigma_r))
    return np.sum(weights * win, axis=-1) / np.sum(weights, axis=-1)


def psnr(original, processed):
    mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)
    return 10 * np.log10(255 * 255 / mse)


img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

size = int(input('Enter window size (3 or 5): '))
sigma_g = float(input('Enter Gaussian noise standard deviation (e.g. 20): '))
var_s = float(input('Enter speckle noise variance (e.g. 0.04): '))

rng = np.random.default_rng(0)
f = gray.astype(np.float64)

# Gaussian noise: g = f + n,  n ~ N(0, sigma^2)
gaussian_noisy = np.clip(f + rng.normal(0, sigma_g, f.shape), 0, 255).astype(np.uint8)

# Speckle (multiplicative) noise: g = f + f * n,  n ~ N(0, var)
speckle_noisy = np.clip(f + f * rng.normal(0, np.sqrt(var_s), f.shape), 0, 255).astype(np.uint8)

filters = {
    'Wiener': lambda x: wiener_filter(x, size),
    'Median': lambda x: median_filter(x, size),
    'Gaussian': lambda x: gaussian_filter(x, size, sigma=1.0),
    'Bilateral': lambda x: bilateral_filter(x, size, sigma_s=2.0, sigma_r=30.0),
}

noisy_images = {'Gaussian noise': gaussian_noisy, 'Speckle noise': speckle_noisy}

fig, ax = plt.subplots(2, 6, figsize=(24, 8))
print('\nPSNR (dB) with %dx%d window' % (size, size))
print('%-16s %8s %8s %8s %8s %10s' % ('Noise', 'Noisy', 'Wiener', 'Median', 'Gaussian', 'Bilateral'))

for r, (noise_name, noisy) in enumerate(noisy_images.items()):
    ax[r, 0].imshow(gray, cmap='gray', vmin=0, vmax=255)
    ax[r, 0].set_title('Original')
    ax[r, 1].imshow(noisy, cmap='gray', vmin=0, vmax=255)
    ax[r, 1].set_title('%s\nPSNR = %.2f dB' % (noise_name, psnr(gray, noisy)))
    row = [psnr(gray, noisy)]
    for c, (filter_name, apply) in enumerate(filters.items()):
        out = np.clip(apply(noisy), 0, 255).astype(np.uint8)
        value = psnr(gray, out)
        row.append(value)
        ax[r, c + 2].imshow(out, cmap='gray', vmin=0, vmax=255)
        ax[r, c + 2].set_title('%s filter\nPSNR = %.2f dB' % (filter_name, value))
    print('%-16s %8.2f %8.2f %8.2f %8.2f %10.2f' % (noise_name, *row))

for a in ax.flatten():
    a.axis('off')
plt.tight_layout()
plt.show()
