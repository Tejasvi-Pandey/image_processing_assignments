# Image Processing Lab

Image Processing laboratory assignments written in Python.

The programs use simple logic with OpenCV and NumPy. The image-processing operations are implemented manually instead of using ready-made OpenCV processing functions (inbuilt functions are used only to cross-check results where the assignment asks for a comparison).

## Structure

```text
image_processing_lab/
├── Assignment1/
│   ├── mean_threshold_binary.py
│   └── user_threshold_binary.py
├── Assignment2/
│   ├── rgb_to_gray_mean.py
│   └── rgb_to_gray_weighted.py
├── Assignment3/
│   ├── image_border.py
│   └── image_complement.py
├── Assignment4/
│   ├── log_transform.py
│   ├── gamma_transform.py
│   └── contrast_stretching.py
├── Assignment5/
│   ├── histogram_equalization.py
│   └── histogram_matching.py
├── Assignment6/
│   ├── averaging_filter.py
│   ├── weighted_filter.py
│   └── gaussian_filter.py
├── Assignment7/
│   ├── laplacian_sharpening.py
│   ├── sobel_canny_sharpening.py
│   └── unsharp_masking.py
├── Assignment8/
│   └── noise_generation.py
├── Assignment9/
│   ├── local_binary_pattern.py
│   └── denoising_filters.py
├── Assignment10/
│   ├── adaptive_median_filter.py
│   └── otsu_threshold.py
├── Assignment11/
│   └── assignment11_cnn.ipynb
└── images/
    ├── sample_image.png
    └── reference_image.png
```

## Assignments 5 – 11

| Assignment | Program | What it does |
|---|---|---|
| 5 | `histogram_equalization.py` | Histogram equalization using the CDF mapping `s = (L-1)·CDF(r)`; shows images, histograms and CDFs |
| 5 | `histogram_matching.py` | Histogram matching with `images/reference_image.png`: equalize both images, then `z = G⁻¹(T(r))` |
| 7 | `laplacian_sharpening.py` | Sharpening with 4- and 8-neighbour Laplacian: `g = f − c·∇²f` |
| 7 | `sobel_canny_sharpening.py` | Sobel gradient sharpening, manual Canny edge detector (Gaussian, Sobel, non-max suppression, double threshold, hysteresis) compared with `cv2.Canny`, and Canny-guided sharpening |
| 7 | `unsharp_masking.py` | Unsharp masking / highboost with a 5×5 Gaussian, σ = 3 |
| 8 | `noise_generation.py` | Uniform, Gaussian (Box–Muller), Erlang, exponential and Rayleigh noise generated from their PDF/CDF equations, compared with inbuilt generators (`skimage.util.random_noise` ≈ `imnoise`, NumPy random) using histograms and mean/variance |
| 9 | `local_binary_pattern.py` | 3×3 Local Binary Pattern image and LBP histogram |
| 9 | `denoising_filters.py` | Gaussian and speckle noise removed with Wiener, median, Gaussian and bilateral filters (3×3 or 5×5); PSNR table |
| 10 | `adaptive_median_filter.py` | Adaptive median filter (user inputs initial window and S<sub>max</sub>) vs standard median filter on salt & pepper noise, compared by PSNR |
| 10 | `otsu_threshold.py` | Otsu's global threshold from the between-class variance, compared with `cv2.THRESH_OTSU` |
| 11 | `assignment11_cnn.ipynb` | CNN basics on a 3×3 matrix, custom CNN with loss-curve overfitting analysis, and VGG16 / MobileNet / ResNet50 transfer learning comparison on 600 Tiny ImageNet images |

## Requirements

```text
opencv-python
numpy
matplotlib
scikit-image
```

Assignment 11 also needs `tensorflow`, `scikit-learn`, `pandas` and `pillow`. Open the notebook in Google Colab with a GPU runtime; it downloads Tiny ImageNet automatically.

Run the programs from the repository root using Python, for example:

```text
python Assignment10/adaptive_median_filter.py
```

Each program displays the input and processed images in OpenCV windows and/or Matplotlib figures.
