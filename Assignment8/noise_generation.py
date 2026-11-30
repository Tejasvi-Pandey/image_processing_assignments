import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.util import random_noise

# Every noise is generated from uniform random numbers U ~ U(0, 1) using the
# equations obtained from the PDF / CDF of the distribution (inverse transform
# method), and compared with an inbuilt generator.
#
# Python has no exact `imnoise`; skimage.util.random_noise is its equivalent and
# supports Gaussian noise. imnoise (and random_noise) have no uniform, Erlang,
# exponential or Rayleigh option, so NumPy's inbuilt random generators are used
# for those comparisons.

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

h, w = gray.shape
rng = np.random.default_rng(0)


def U(shape=(h, w)):
    return rng.random(shape)


# 1. Uniform: p(z) = 1/(b-a) for a <= z <= b  ->  z = a + (b - a) U
def uniform_noise(a, b):
    return a + (b - a) * U()


# 2. Gaussian: p(z) = exp(-(z-mean)^2 / 2 sigma^2) / (sqrt(2 pi) sigma)
#    Box-Muller transform: z = mean + sigma * sqrt(-2 ln U1) cos(2 pi U2)
def gaussian_noise(mean, sigma):
    u1 = 1 - U()
    u2 = U()
    return mean + sigma * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)


# 3. Exponential: p(z) = a exp(-a z), CDF F(z) = 1 - exp(-a z)  ->  z = -ln(1 - U) / a
def exponential_noise(a):
    return -np.log(1 - U()) / a


# 4. Erlang (gamma): p(z) = a^b z^(b-1) exp(-a z) / (b-1)!
#    Sum of b independent exponential variables with parameter a
def erlang_noise(a, b):
    z = np.zeros((h, w), dtype=np.float64)
    for _ in range(b):
        z += exponential_noise(a)
    return z


# 5. Rayleigh: p(z) = (2/b)(z-a) exp(-(z-a)^2 / b), CDF F(z) = 1 - exp(-(z-a)^2 / b)
#    -> z = a + sqrt(-b ln(1 - U))
def rayleigh_noise(a, b):
    return a + np.sqrt(-b * np.log(1 - U()))


def add_noise(image, noise):
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


# Parameters (in gray levels, 0-255)
a_u, b_u = -30, 30
mean_g, sigma_g = 0, 20
a_exp = 0.05
a_erl, b_erl = 0.2, 3
a_ray, b_ray = 0, 800

manual = {
    'Uniform': uniform_noise(a_u, b_u),
    'Gaussian': gaussian_noise(mean_g, sigma_g),
    'Erlang': erlang_noise(a_erl, b_erl),
    'Exponential': exponential_noise(a_exp),
    'Rayleigh': rayleigh_noise(a_ray, b_ray),
}

# Inbuilt generators
gauss_imnoise = random_noise(gray, mode='gaussian', mean=mean_g / 255, var=(sigma_g / 255) ** 2)
gauss_imnoise = (gauss_imnoise * 255).astype(np.float64) - gray  # noise only
inbuilt = {
    'Uniform': rng.uniform(a_u, b_u, (h, w)),
    'Gaussian': gauss_imnoise,
    'Erlang': rng.gamma(shape=b_erl, scale=1 / a_erl, size=(h, w)),
    'Exponential': rng.exponential(scale=1 / a_exp, size=(h, w)),
    'Rayleigh': a_ray + rng.rayleigh(scale=np.sqrt(b_ray / 2), size=(h, w)),
}

# Theoretical mean and variance (Gonzalez & Woods)
theory = {
    'Uniform': ((a_u + b_u) / 2, (b_u - a_u) ** 2 / 12),
    'Gaussian': (mean_g, sigma_g ** 2),
    'Erlang': (b_erl / a_erl, b_erl / a_erl ** 2),
    'Exponential': (1 / a_exp, 1 / a_exp ** 2),
    'Rayleigh': (a_ray + np.sqrt(np.pi * b_ray / 4), b_ray * (4 - np.pi) / 4),
}

print('%-12s %28s %28s %28s' % ('Noise', 'Theory (mean, var)', 'Manual (mean, var)', 'Inbuilt (mean, var)'))
for name in manual:
    t = theory[name]
    m = manual[name]
    b = inbuilt[name]
    print('%-12s %13.2f %14.2f %13.2f %14.2f %13.2f %14.2f' % (
        name, t[0], t[1], m.mean(), m.var(), b.mean(), b.var()))

# Histograms of the generated noise: manual vs inbuilt
fig, ax = plt.subplots(2, 5, figsize=(20, 7))
for c, name in enumerate(manual):
    ax[0, c].hist(manual[name].flatten(), bins=100, density=True, color='tab:blue')
    ax[0, c].set_title(name + ' (from PDF equation)')
    ax[1, c].hist(inbuilt[name].flatten(), bins=100, density=True, color='tab:orange')
    ax[1, c].set_title(name + ' (inbuilt)')
plt.suptitle('Histograms of generated noise')
plt.tight_layout()
plt.show()

# Noisy images: manual vs inbuilt
fig, ax = plt.subplots(2, 6, figsize=(22, 7))
ax[0, 0].imshow(gray, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original')
ax[1, 0].imshow(gray, cmap='gray', vmin=0, vmax=255)
ax[1, 0].set_title('Original')
for c, name in enumerate(manual):
    ax[0, c + 1].imshow(add_noise(gray, manual[name]), cmap='gray', vmin=0, vmax=255)
    ax[0, c + 1].set_title(name + ' (manual)')
    ax[1, c + 1].imshow(add_noise(gray, inbuilt[name]), cmap='gray', vmin=0, vmax=255)
    ax[1, c + 1].set_title(name + ' (inbuilt)')
for a in ax.flatten():
    a.axis('off')
plt.tight_layout()
plt.show()

# Histogram of noisy image of a constant (flat) image shows the noise PDF shape clearly
flat = np.full((h, w), 128, dtype=np.uint8)
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for c, name in enumerate(manual):
    noisy_flat = add_noise(flat, manual[name])
    ax[c].hist(noisy_flat.flatten(), bins=256, range=(0, 255), color='gray')
    ax[c].set_title(name + ' noise on flat image (128)')
plt.tight_layout()
plt.show()
