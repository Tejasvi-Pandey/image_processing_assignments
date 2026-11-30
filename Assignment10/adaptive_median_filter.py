import cv2
import numpy as np
import matplotlib.pyplot as plt


def window_stats(image, size):
    # z_min, z_med, z_max of the size x size neighbourhood of every pixel
    pad = size // 2
    h, w = image.shape
    padded = np.pad(image.astype(np.float64), pad, mode='edge')
    stack = []
    for i in range(size):
        for j in range(size):
            stack.append(padded[i:i+h, j:j+w])
    stack = np.stack(stack, axis=-1)
    return stack.min(axis=-1), np.median(stack, axis=-1), stack.max(axis=-1)


def median_filter(image, size):
    return window_stats(image, size)[1].astype(np.uint8)


def adaptive_median_filter(image, s_init, s_max):
    z_xy = image.astype(np.float64)
    output = np.zeros_like(z_xy)
    done = np.zeros(image.shape, dtype=bool)
    size = s_init

    while size <= s_max:
        z_min, z_med, z_max = window_stats(image, size)

        # Level A: is z_med an impulse?
        A1 = z_med - z_min
        A2 = z_med - z_max
        level_a = (A1 > 0) & (A2 < 0) & ~done

        # Level B: is z_xy an impulse?
        B1 = z_xy - z_min
        B2 = z_xy - z_max
        keep = (B1 > 0) & (B2 < 0)
        output[level_a & keep] = z_xy[level_a & keep]      # z_xy is not an impulse -> keep it
        output[level_a & ~keep] = z_med[level_a & ~keep]   # z_xy is an impulse -> replace with z_med
        done |= level_a

        size += 2
        if size > s_max:
            # Window reached S_max: output z_med for pixels still undecided
            output[~done] = z_med[~done]

    return output.astype(np.uint8)


def psnr(original, processed):
    mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(255 * 255 / mse)


img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

s_init = int(input('Enter initial window size (odd, e.g. 3): '))
s_max = int(input('Enter maximum window size Smax (odd, e.g. 7): '))
density = float(input('Enter salt & pepper noise density (e.g. 0.25): '))

if s_init % 2 == 0 or s_max % 2 == 0 or s_init > s_max:
    raise ValueError('Window sizes must be odd and initial size <= Smax')

# Salt and pepper noise
rng = np.random.default_rng(0)
noisy = gray.copy()
r = rng.random(gray.shape)
noisy[r < density / 2] = 0
noisy[(r >= density / 2) & (r < density)] = 255

median_init = median_filter(noisy, s_init)
median_max = median_filter(noisy, s_max)
adaptive = adaptive_median_filter(noisy, s_init, s_max)

results = [
    ('Noisy image', noisy),
    ('Median filter %dx%d' % (s_init, s_init), median_init),
    ('Median filter %dx%d' % (s_max, s_max), median_max),
    ('Adaptive median (%d -> %d)' % (s_init, s_max), adaptive),
]

print('\nPSNR comparison (salt & pepper density = %.2f)' % density)
for name, image in results:
    print('%-30s %.2f dB' % (name, psnr(gray, image)))

fig, ax = plt.subplots(1, 5, figsize=(22, 5))
ax[0].imshow(gray, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Original')
for c, (name, image) in enumerate(results):
    ax[c + 1].imshow(image, cmap='gray', vmin=0, vmax=255)
    ax[c + 1].set_title('%s\nPSNR = %.2f dB' % (name, psnr(gray, image)))
for a in ax:
    a.axis('off')
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 4))
plt.bar([n for n, _ in results], [psnr(gray, i) for _, i in results], color=['gray', 'tab:blue', 'tab:blue', 'tab:green'])
plt.ylabel('PSNR (dB)')
plt.title('Median vs Adaptive Median Filter')
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
