"""
Custom Digital Image Processing Algorithms
==========================================
All image processing operations in this module are implemented from scratch
using pure NumPy and standard Python loops — without using OpenCV (cv2),
scipy.ndimage, scikit-image, or PIL.ImageFilter.

Image conventions:
- Grayscale image: 2D numpy.ndarray of shape (H, W), dtype uint8 [0..255]
- RGB image:       3D numpy.ndarray of shape (H, W, 3), dtype uint8 [0..255]
"""

import numpy as np


# ============================================================================
# Helper Utilities
# ============================================================================

def is_grayscale(img: np.ndarray) -> bool:
    """Return True if the image is 2D grayscale."""
    return img.ndim == 2


def ensure_uint8(arr: np.ndarray) -> np.ndarray:
    """Clip values to [0, 255] and cast to uint8."""
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def ensure_grayscale(img: np.ndarray) -> np.ndarray:
    """Automatically convert RGB images to grayscale when a filter requires 2D input."""
    if img.ndim == 2:
        return img.astype(np.uint8)
    return rgb_to_grayscale(img)


def pad_reflect_2d(channel: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    """Pad a 2D array using edge replication so borders don't produce dark frames."""
    return np.pad(channel, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")


def apply_per_channel(img: np.ndarray, func_2d, *args, **kwargs) -> np.ndarray:
    """Apply a 2D spatial/frequency function to grayscale directly or per RGB channel."""
    if img.ndim == 2:
        return func_2d(img, *args, **kwargs)
    channels = [func_2d(img[:, :, c], *args, **kwargs) for c in range(img.shape[2])]
    return np.stack(channels, axis=2)


# ============================================================================
# 1. Convert to Grayscale
# ============================================================================

def rgb_to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to grayscale using the standard luminance formula:
        Gray = 0.299 * R + 0.587 * G + 0.114 * B
    If the image is already grayscale, return a copy as uint8.
    """
    if img.ndim == 2:
        return ensure_uint8(img)

    r = img[:, :, 0].astype(np.float64)
    g = img[:, :, 1].astype(np.float64)
    b = img[:, :, 2].astype(np.float64)

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return ensure_uint8(gray)


# ============================================================================
# 2. Black & White (Binary Thresholding)
# ============================================================================

def threshold_image(img: np.ndarray, threshold: int = 128) -> np.ndarray:
    """
    Convert image to binary black & white using global thresholding:
        output(x, y) = 255 if gray(x, y) >= T else 0
    Automatically converts RGB input to grayscale first.
    """
    gray = ensure_grayscale(img)
    binary = np.where(gray >= int(threshold), 255, 0)
    return binary.astype(np.uint8)


# ============================================================================
# 3. Brighter / Darker (Brightness Adjustment)
# ============================================================================

def adjust_brightness(img: np.ndarray, bias: float = 40.0) -> np.ndarray:
    """
    Adjust brightness by adding a constant bias to every pixel and clipping to [0, 255]:
        output = clip(img + bias, 0, 255)
    Positive bias makes the image brighter; negative bias makes it darker.
    """
    adjusted = img.astype(np.float64) + float(bias)
    return ensure_uint8(adjusted)


# ============================================================================
# 4. Improve Contrast (Contrast Stretching & Histogram Equalization)
# ============================================================================

def _contrast_stretch_channel(channel: np.ndarray) -> np.ndarray:
    """Stretch intensity range [r_min, r_max] linearly to [0, 255]."""
    ch = channel.astype(np.float64)
    r_min = np.percentile(ch, 1.0)
    r_max = np.percentile(ch, 99.0)
    if r_max - r_min < 1e-6:
        r_min = float(np.min(ch))
        r_max = float(np.max(ch))
    if r_max - r_min < 1e-6:
        return ensure_uint8(ch)

    stretched = ((ch - r_min) / (r_max - r_min)) * 255.0
    return ensure_uint8(stretched)


def contrast_stretching(img: np.ndarray) -> np.ndarray:
    """
    Linearly expand the dynamic range of pixel intensities across [0, 255].
    Works on both grayscale and RGB images.
    """
    return apply_per_channel(img, _contrast_stretch_channel)


def _hist_eq_2d(gray: np.ndarray) -> np.ndarray:
    """Compute histogram, PDF, and CDF from scratch to equalize a 2D channel."""
    flat = gray.ravel()
    total_pixels = flat.size

    # Compute 256-bin histogram manually via bincount
    hist = np.bincount(flat, minlength=256).astype(np.float64)

    # Probability Density Function (PDF) and Cumulative Distribution Function (CDF)
    pdf = hist / total_pixels
    cdf = np.cumsum(pdf)

    # Map intensities to [0, 255]
    transfer_lut = ensure_uint8(255.0 * cdf)
    return transfer_lut[gray]


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Improve global contrast using Histogram Equalization.
    - For grayscale images: equalizes the 2D intensity channel directly.
    - For RGB images: equalizes luminance intensity while preserving color ratios
      so colors don't shift unnaturally.
    """
    if img.ndim == 2:
        return _hist_eq_2d(img)

    gray = rgb_to_grayscale(img)
    eq_gray = _hist_eq_2d(gray).astype(np.float64)
    orig_gray = gray.astype(np.float64)

    # Scale RGB channels proportionally to the equalized luminance
    ratio = (eq_gray + 1.0) / (orig_gray + 1.0)
    out = img.astype(np.float64) * ratio[:, :, np.newaxis]
    return ensure_uint8(out)


# ============================================================================
# 5. Fix Dark / Bright Image (Gamma Correction)
# ============================================================================

def gamma_correction(img: np.ndarray, gamma: float = None) -> np.ndarray:
    """
    Apply power-law (gamma) transformation:
        s = 255 * (r / 255) ^ gamma
    - gamma < 1 brightens dark details
    - gamma > 1 darkens washed-out bright images
    If gamma is None, automatically chooses an optimal gamma from image mean intensity.
    """
    if gamma is None:
        mean_val = float(np.mean(ensure_grayscale(img)))
        if mean_val < 105:
            gamma = 0.6  # Image is dark -> brighten midtones
        elif mean_val > 165:
            gamma = 1.6  # Image is overly bright -> deepen tones
        else:
            gamma = 0.8

    gamma = max(0.1, float(gamma))
    normalized = img.astype(np.float64) / 255.0
    corrected = 255.0 * np.power(normalized, gamma)
    return ensure_uint8(corrected)


# ============================================================================
# 6. Remove Noise & Spatial Smoothing (Average Filter & Median Filter)
# ============================================================================

def _sliding_windows_2d(channel: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    Extract all (kernel_size x kernel_size) neighborhoods for every pixel
    using pure NumPy indexing loops over the small kernel window.
    Returns array of shape (H, W, kernel_size * kernel_size).
    """
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = pad_reflect_2d(channel, pad, pad)
    h, w = channel.shape

    neighbors = []
    for dy in range(k):
        for dx in range(k):
            neighbors.append(padded[dy:dy + h, dx:dx + w])
    return np.stack(neighbors, axis=-1)


def median_filter(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Non-linear spatial Median Filter — ideal for removing salt-and-pepper noise
    while preserving sharp object edges.
    """
    def _median_2d(ch: np.ndarray) -> np.ndarray:
        windows = _sliding_windows_2d(ch, kernel_size)
        med = np.median(windows, axis=-1)
        return ensure_uint8(med)

    return apply_per_channel(img, _median_2d)


def average_filter(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Linear spatial Box / Average Filter — smooths random noise and blurs details
    by averaging all pixels inside a (k x k) neighborhood.
    """
    def _avg_2d(ch: np.ndarray) -> np.ndarray:
        windows = _sliding_windows_2d(ch.astype(np.float64), kernel_size)
        avg = np.mean(windows, axis=-1)
        return ensure_uint8(avg)

    return apply_per_channel(img, _avg_2d)


# ============================================================================
# 7, 9, 10. Frequency Domain Filters (2D FFT)
# ============================================================================

def _frequency_distance_grid(rows: int, cols: int) -> np.ndarray:
    """Compute Euclidean distance D(u, v) from the shifted FFT center."""
    cy, cx = rows / 2.0, cols / 2.0
    u = np.arange(rows, dtype=np.float64) - cy
    v = np.arange(cols, dtype=np.float64) - cx
    vv, uu = np.meshgrid(v, u)
    return np.sqrt(uu ** 2 + vv ** 2)


def _apply_fft_mask_2d(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Transform 2D image to frequency domain, multiply by H(u,v), and inverse FFT."""
    f_transform = np.fft.fft2(channel.astype(np.float64))
    f_shifted = np.fft.fftshift(f_transform)
    filtered_shift = f_shifted * mask
    f_ishift = np.fft.ifftshift(filtered_shift)
    reconstructed = np.real(np.fft.ifft2(f_ishift))
    return reconstructed


def ideal_lowpass_filter(img: np.ndarray, cutoff: float = 35.0) -> np.ndarray:
    """
    Ideal Low-Pass Filter (ILPF) in the frequency domain:
        H(u, v) = 1 if D(u, v) <= D0 else 0
    """
    d0 = max(1.0, float(cutoff))

    def _ilpf_2d(ch: np.ndarray) -> np.ndarray:
        dist = _frequency_distance_grid(*ch.shape)
        mask = (dist <= d0).astype(np.float64)
        return ensure_uint8(_apply_fft_mask_2d(ch, mask))

    return apply_per_channel(img, _ilpf_2d)


def ideal_highpass_filter(img: np.ndarray, cutoff: float = 25.0) -> np.ndarray:
    """
    Ideal High-Pass Filter (IHPF) in the frequency domain:
        H(u, v) = 0 if D(u, v) <= D0 else 1
    Converts RGB input to grayscale automatically to highlight fine frequency edges.
    """
    gray = ensure_grayscale(img)
    d0 = max(1.0, float(cutoff))
    dist = _frequency_distance_grid(*gray.shape)
    mask = (dist > d0).astype(np.float64)
    res = np.abs(_apply_fft_mask_2d(gray, mask))
    return _contrast_stretch_channel(res)


def gaussian_lowpass_filter(img: np.ndarray, cutoff: float = 35.0) -> np.ndarray:
    """
    Gaussian Low-Pass Filter (GLPF) in the frequency domain (smooth blur, zero ringing):
        H(u, v) = exp(-D(u, v)^2 / (2 * D0^2))
    """
    d0 = max(1.0, float(cutoff))

    def _glpf_2d(ch: np.ndarray) -> np.ndarray:
        dist = _frequency_distance_grid(*ch.shape)
        mask = np.exp(-(dist ** 2) / (2.0 * (d0 ** 2)))
        return ensure_uint8(_apply_fft_mask_2d(ch, mask))

    return apply_per_channel(img, _glpf_2d)


def gaussian_highpass_filter(img: np.ndarray, cutoff: float = 25.0) -> np.ndarray:
    """
    Gaussian High-Pass Filter (GHPF) in the frequency domain:
        H(u, v) = 1 - exp(-D(u, v)^2 / (2 * D0^2))
    """
    gray = ensure_grayscale(img)
    d0 = max(1.0, float(cutoff))
    dist = _frequency_distance_grid(*gray.shape)
    mask = 1.0 - np.exp(-(dist ** 2) / (2.0 * (d0 ** 2)))
    res = np.abs(_apply_fft_mask_2d(gray, mask))
    return _contrast_stretch_channel(res)


def butterworth_lowpass_filter(img: np.ndarray, cutoff: float = 35.0, order: int = 2) -> np.ndarray:
    """
    Butterworth Low-Pass Filter (BLPF) in the frequency domain:
        H(u, v) = 1 / (1 + (D(u, v) / D0)^(2n))
    """
    d0 = max(1.0, float(cutoff))
    n = max(1, int(order))

    def _blpf_2d(ch: np.ndarray) -> np.ndarray:
        dist = _frequency_distance_grid(*ch.shape)
        mask = 1.0 / (1.0 + np.power(dist / d0, 2 * n))
        return ensure_uint8(_apply_fft_mask_2d(ch, mask))

    return apply_per_channel(img, _blpf_2d)


def butterworth_highpass_sharpen(
    img: np.ndarray, cutoff: float = 30.0, order: int = 2, strength: float = 1.2
) -> np.ndarray:
    """
    Sharpen an image using Butterworth High-Pass Filtering (high-frequency emphasis):
        H_hp(u, v) = 1 / (1 + (D0 / D(u, v))^(2n))
        H_emphasis(u, v) = 1 + strength * H_hp(u, v)
    Enhances crisp edges and textures while preserving the original image tones.
    """
    d0 = max(1.0, float(cutoff))
    n = max(1, int(order))
    k = max(0.1, float(strength))

    def _bhp_sharpen_2d(ch: np.ndarray) -> np.ndarray:
        dist = _frequency_distance_grid(*ch.shape)
        # Avoid division by zero at the DC center (0, 0)
        safe_dist = np.where(dist == 0, 1e-9, dist)
        h_hp = 1.0 / (1.0 + np.power(d0 / safe_dist, 2 * n))
        h_hp[dist == 0] = 0.0
        emphasis_mask = 1.0 + k * h_hp
        return ensure_uint8(_apply_fft_mask_2d(ch, emphasis_mask))

    return apply_per_channel(img, _bhp_sharpen_2d)


# ============================================================================
# 8. Edge Detection (Sobel & Laplacian Spatial Convolution)
# ============================================================================

def convolve2d(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Custom 2D spatial convolution implemented from scratch using NumPy.
    """
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = pad_reflect_2d(channel.astype(np.float64), pad_h, pad_w)
    h, w = channel.shape

    # Flip kernel for mathematical convolution
    flipped = kernel[::-1, ::-1]
    output = np.zeros((h, w), dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            weight = flipped[i, j]
            if weight != 0:
                output += weight * padded[i:i + h, j:j + w]
    return output


def sobel_edge_detection(img: np.ndarray) -> np.ndarray:
    """
    Detect edges using 3x3 horizontal and vertical Sobel gradient operators:
        G = sqrt(Gx^2 + Gy^2)
    Automatically converts RGB images to grayscale first.
    """
    gray = ensure_grayscale(img)

    kx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)

    ky = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float64)

    gx = convolve2d(gray, kx)
    gy = convolve2d(gray, ky)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    max_val = float(np.max(magnitude))
    if max_val > 1e-6:
        magnitude = (magnitude / max_val) * 255.0
    return ensure_uint8(magnitude)


def laplacian_edge_detection(img: np.ndarray) -> np.ndarray:
    """
    Detect edges using the 2nd-order 8-neighbor Laplacian operator.
    Automatically converts RGB images to grayscale first.
    """
    gray = ensure_grayscale(img)

    kernel = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=np.float64)

    response = np.abs(convolve2d(gray, kernel))
    return _contrast_stretch_channel(response)


# ============================================================================
# 11. Separate Objects / Segmentation
#     (A) Edge-Based Segmentation + Morphological Hole Filling
#     (B) KNN Color Segmentation
# ============================================================================

def _binary_dilate(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Binary dilation on boolean array using sliding windows."""
    windows = _sliding_windows_2d(mask.astype(np.uint8), kernel_size)
    return np.max(windows, axis=-1) > 0


def _binary_erode(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Binary erosion on boolean array using sliding windows."""
    windows = _sliding_windows_2d(mask.astype(np.uint8), kernel_size)
    return np.min(windows, axis=-1) > 0


def fill_holes_binary(binary_mask: np.ndarray) -> np.ndarray:
    """
    Fill enclosed holes inside binary foreground objects from scratch.
    Algorithm:
      1. Pad the binary mask with a 1-pixel border of 0 (guaranteed background).
      2. Perform Breadth-First Search (BFS) flood fill from (0, 0) through all
         4-connected background (False) pixels reachable from the outside border.
      3. Any pixel NOT reached by the exterior flood fill is either foreground
         or an enclosed interior hole — so the complement of exterior is the
         hole-filled object mask!
    """
    h, w = binary_mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:h + 1, 1:w + 1] = binary_mask.astype(bool)

    exterior = np.zeros_like(padded, dtype=bool)
    exterior[0, 0] = True

    # Fast frontier BFS queue using flat coordinates
    ph, pw = padded.shape
    queue = [(0, 0)]
    head = 0

    while head < len(queue):
        r, c = queue[head]
        head += 1

        if r > 0 and not padded[r - 1, c] and not exterior[r - 1, c]:
            exterior[r - 1, c] = True
            queue.append((r - 1, c))
        if r + 1 < ph and not padded[r + 1, c] and not exterior[r + 1, c]:
            exterior[r + 1, c] = True
            queue.append((r + 1, c))
        if c > 0 and not padded[r, c - 1] and not exterior[r, c - 1]:
            exterior[r, c - 1] = True
            queue.append((r, c - 1))
        if c + 1 < pw and not padded[r, c + 1] and not exterior[r, c + 1]:
            exterior[r, c + 1] = True
            queue.append((r, c + 1))

    filled = ~exterior[1:h + 1, 1:w + 1]
    return filled


def edge_based_segmentation(img: np.ndarray, edge_threshold: int = 55) -> np.ndarray:
    """
    Segment foreground objects using Edge-Based Segmentation + Hole Filling:
      1. Smooth subtle noise with a 3x3 average filter.
      2. Compute Sobel edge magnitude.
      3. Threshold strong object boundaries.
      4. Close small boundary gaps (dilation followed by erosion).
      5. Fill enclosed object interiors using BFS flood-fill hole filling.
      6. Highlight segmented objects cleanly over darkened background.
    """
    gray = ensure_grayscale(img)
    smoothed = average_filter(gray, kernel_size=3)
    edges = sobel_edge_detection(smoothed)

    edge_mask = edges >= int(edge_threshold)
    # Morphological closing to bridge small gaps along object contours
    closed = _binary_erode(_binary_dilate(edge_mask, 3), 3)
    filled_mask = fill_holes_binary(closed)

    # Slight opening to remove isolated 1-pixel stray edge specks
    clean_mask = _binary_dilate(_binary_erode(filled_mask, 3), 3)

    # Produce clear segmented visualization: preserve original object pixels, dim background
    if img.ndim == 2:
        result = np.where(clean_mask, img, (img.astype(np.float64) * 0.15)).astype(np.uint8)
        # Draw crisp white contour around detected objects
        boundary = clean_mask & (~_binary_erode(clean_mask, 3))
        result[boundary] = 255
        return result

    mask_3d = clean_mask[:, :, np.newaxis]
    dimmed = (img.astype(np.float64) * 0.18).astype(np.uint8)
    result = np.where(mask_3d, img, dimmed)
    boundary = clean_mask & (~_binary_erode(clean_mask, 3))
    result[boundary] = np.array([56, 189, 248], dtype=np.uint8)
    return result


def knn_color_segmentation(
    img: np.ndarray, n_segments: int = 4, k_neighbors: int = 5
) -> np.ndarray:
    """
    Segment an image into distinct color/intensity regions using pure-NumPy
    K-Nearest Neighbors (KNN) Color Segmentation:
      1. Extract representative color prototypes & labeled reference samples
         from the image using deterministic spatial sampling + centroid refinement.
      2. Classify every pixel in the image by finding its K nearest labeled
         reference samples in RGB/intensity space (Euclidean distance) and
         taking a majority vote among the K neighbors.
      3. Paint each pixel with the mean color of its assigned segment class.
    """
    n_classes = max(2, min(8, int(n_segments)))
    k_nn = max(1, min(15, int(k_neighbors)))

    if img.ndim == 2:
        pixels = img.reshape(-1, 1).astype(np.float64)
    else:
        pixels = img.reshape(-1, 3).astype(np.float64)

    num_pixels, channels = pixels.shape

    # Step 1: Subsample pixels deterministically to discover dominant color regions
    step = max(1, num_pixels // 3000)
    sample_pixels = pixels[::step]

    # Initialize class prototypes evenly across intensity quantiles
    luminance = np.mean(sample_pixels, axis=1)
    sorted_idx = np.argsort(luminance)
    quantiles = np.linspace(0, len(sorted_idx) - 1, n_classes + 2)[1:-1].astype(int)
    prototypes = sample_pixels[sorted_idx[quantiles]].copy()

    # Refine color prototypes (8 iterations)
    sample_labels = np.zeros(len(sample_pixels), dtype=np.int32)
    for _ in range(8):
        # Distance from each sample to prototypes: (M, C)
        diffs = sample_pixels[:, np.newaxis, :] - prototypes[np.newaxis, :, :]
        dists_sq = np.sum(diffs ** 2, axis=2)
        sample_labels = np.argmin(dists_sq, axis=1)
        for c_idx in range(n_classes):
            members = sample_pixels[sample_labels == c_idx]
            if len(members) > 0:
                prototypes[c_idx] = np.mean(members, axis=0)

    # Step 2: Build balanced KNN training reference set (up to 40 reference points per class)
    ref_features = []
    ref_labels = []
    for c_idx in range(n_classes):
        members = sample_pixels[sample_labels == c_idx]
        if len(members) == 0:
            ref_features.append(prototypes[c_idx:c_idx + 1])
            ref_labels.append(np.array([c_idx], dtype=np.int32))
        else:
            pick_step = max(1, len(members) // 40)
            chosen = members[::pick_step][:40]
            ref_features.append(chosen)
            ref_labels.append(np.full(len(chosen), c_idx, dtype=np.int32))

    train_x = np.vstack(ref_features)          # Shape: (R, channels)
    train_y = np.concatenate(ref_labels)       # Shape: (R,)
    k_eff = min(k_nn, len(train_y))

    # Step 3: Classify all image pixels in memory-friendly chunks via actual KNN voting
    pred_labels = np.empty(num_pixels, dtype=np.int32)
    chunk_size = 25000
    train_norm_sq = np.sum(train_x ** 2, axis=1)[np.newaxis, :]  # (1, R)

    for start in range(0, num_pixels, chunk_size):
        end = min(start + chunk_size, num_pixels)
        batch = pixels[start:end]  # (B, channels)

        # Squared Euclidean distance: ||x||^2 + ||t||^2 - 2 x.t^T
        batch_norm_sq = np.sum(batch ** 2, axis=1, keepdims=True)
        dists_sq = batch_norm_sq + train_norm_sq - 2.0 * (batch @ train_x.T)

        # Find indices of K nearest training neighbors
        knn_idx = np.argpartition(dists_sq, kth=k_eff - 1, axis=1)[:, :k_eff]
        knn_votes = train_y[knn_idx]  # (B, k_eff)

        # Majority vote across the K nearest neighbors for each pixel
        vote_counts = np.zeros(( end - start, n_classes ), dtype=np.int32)
        for c_idx in range(n_classes):
            vote_counts[:, c_idx] = np.sum(knn_votes == c_idx, axis=1)
        pred_labels[start:end] = np.argmax(vote_counts, axis=1)

    # Compute final mean color of each predicted region
    palette = prototypes.copy()
    for c_idx in range(n_classes):
        region = pixels[pred_labels == c_idx]
        if len(region) > 0:
            palette[c_idx] = np.mean(region, axis=0)

    segmented = palette[pred_labels].reshape(img.shape)
    return ensure_uint8(segmented)


# ============================================================================
# Bonus: Synthetic Noise Generators (for testing noise removal)
# ============================================================================

def add_salt_and_pepper_noise(img: np.ndarray, amount: float = 0.06) -> np.ndarray:
    """
    Corrupt random pixels with pure black (0 - pepper) and pure white (255 - salt)
    to let the user test impulse noise removal.
    """
    prob = max(0.005, min(0.4, float(amount)))
    rng = np.random.default_rng()
    noisy = img.copy()
    h, w = img.shape[:2]

    rand_map = rng.random((h, w))
    salt_mask = rand_map < (prob / 2.0)
    pepper_mask = (rand_map >= (prob / 2.0)) & (rand_map < prob)

    noisy[salt_mask] = 255
    noisy[pepper_mask] = 0
    return noisy


def add_gaussian_noise(img: np.ndarray, sigma: float = 22.0) -> np.ndarray:
    """
    Add zero-mean Gaussian random noise to test spatial & frequency smoothing filters.
    """
    std = max(2.0, min(90.0, float(sigma)))
    rng = np.random.default_rng()
    noise = rng.normal(0.0, std, size=img.shape)
    return ensure_uint8(img.astype(np.float64) + noise)


# ============================================================================
# Smart Goal Dispatcher ("User picks the goal, backend decides the algorithm")
# ============================================================================

def detect_salt_and_pepper_ratio(img: np.ndarray) -> float:
    """Estimate fraction of extreme impulse (0 or 255) pixels in the image."""
    gray = ensure_grayscale(img)
    extremes = np.sum((gray <= 2) | (gray >= 253))
    return float(extremes) / float(gray.size)


def dispatch_goal(img: np.ndarray, goal: str, params: dict = None) -> tuple[np.ndarray, dict]:
    """
    Map a user-friendly goal to the right background algorithm(s),
    automatically analyzing image properties when 'auto' mode is chosen.

    Returns:
        (result_image_ndarray, metadata_dict)
    """
    params = params or {}
    variant = params.get("variant", "auto")

    if goal == "grayscale":
        res = rgb_to_grayscale(img)
        algo = "RGB → Grayscale (0.299R + 0.587G + 0.114B)"

    elif goal == "binary":
        t = int(params.get("threshold", 128))
        res = threshold_image(img, threshold=t)
        algo = f"Binary Thresholding (T = {t})"

    elif goal == "brightness":
        bias = float(params.get("bias", 40))
        res = adjust_brightness(img, bias=bias)
        direction = "Brighter" if bias >= 0 else "Darker"
        algo = f"Brightness Adjustment ({direction}, bias = {bias:+.0f})"

    elif goal == "contrast":
        if variant == "stretch":
            res = contrast_stretching(img)
            algo = "Contrast Stretching (1st–99th Percentile Linear Map)"
        elif variant == "equalize":
            res = histogram_equalization(img)
            algo = "Histogram Equalization (CDF Intensity Remapping)"
        else:
            # Smart decision: if dynamic range is narrow, stretch; otherwise equalize histogram
            gray = ensure_grayscale(img)
            dyn_range = float(np.percentile(gray, 98) - np.percentile(gray, 2))
            if dyn_range < 135:
                res = contrast_stretching(img)
                algo = "Auto Selected: Contrast Stretching (narrow range detected)"
            else:
                res = histogram_equalization(img)
                algo = "Auto Selected: Histogram Equalization (redistributing tones)"

    elif goal == "fix_exposure":
        auto_gamma = params.get("auto_gamma", False)
        if auto_gamma or "gamma" not in params:
            mean_val = float(np.mean(ensure_grayscale(img)))
            g = 0.58 if mean_val < 110 else (1.65 if mean_val > 160 else 0.82)
            res = gamma_correction(img, gamma=g)
            algo = f"Auto Gamma Correction (γ = {g:.2f} based on mean luminance {mean_val:.0f})"
        else:
            g = float(params.get("gamma", 0.65))
            res = gamma_correction(img, gamma=g)
            algo = f"Gamma Correction (γ = {g:.2f})"

    elif goal == "denoise":
        k = int(params.get("kernel_size", 3))
        if variant == "median":
            res = median_filter(img, kernel_size=k)
            algo = f"Median Filter ({k}×{k} window)"
        elif variant == "average":
            res = average_filter(img, kernel_size=k)
            algo = f"Average Filter ({k}×{k} window)"
        else:
            # Smart decision: detect salt & pepper impulse spikes vs smooth Gaussian noise
            sp_ratio = detect_salt_and_pepper_ratio(img)
            if sp_ratio > 0.015:
                res = median_filter(img, kernel_size=k)
                algo = f"Auto Selected: Median Filter ({k}×{k}) — impulse noise detected"
            else:
                res = average_filter(img, kernel_size=k)
                algo = f"Auto Selected: Average Filter ({k}×{k}) — general noise smoothing"

    elif goal == "blur":
        k = int(params.get("kernel_size", 5))
        cutoff = float(params.get("cutoff", 30))
        order = int(params.get("order", 2))
        if variant == "average":
            res = average_filter(img, kernel_size=k)
            algo = f"Spatial Average Filter ({k}×{k})"
        elif variant == "butterworth":
            res = butterworth_lowpass_filter(img, cutoff=cutoff, order=order)
            algo = f"Butterworth Low-Pass FFT (D₀ = {cutoff:.0f}, n = {order})"
        else:
            # Default / Gaussian FFT smooths naturally without ringing
            res = gaussian_lowpass_filter(img, cutoff=cutoff)
            algo = f"Gaussian Low-Pass FFT (D₀ = {cutoff:.0f})"

    elif goal == "edges":
        if variant == "laplacian":
            res = laplacian_edge_detection(img)
            algo = "Laplacian 2nd-Order Edge Detector"
        else:
            res = sobel_edge_detection(img)
            algo = "Sobel Gradient Edge Detector (Gx, Gy)"

    elif goal == "sharpen":
        cutoff = float(params.get("cutoff", 28))
        order = int(params.get("order", 2))
        strength = float(params.get("strength", 1.25))
        res = butterworth_highpass_sharpen(img, cutoff=cutoff, order=order, strength=strength)
        algo = f"Butterworth High-Pass Sharpening (D₀ = {cutoff:.0f}, n = {order}, boost = {strength:.2f})"

    elif goal == "frequency":
        cutoff = float(params.get("cutoff", 30))
        if variant == "ideal_lp":
            res = ideal_lowpass_filter(img, cutoff=cutoff)
            algo = f"Ideal Low-Pass Filter (FFT, D₀ = {cutoff:.0f})"
        elif variant == "ideal_hp":
            res = ideal_highpass_filter(img, cutoff=cutoff)
            algo = f"Ideal High-Pass Filter (FFT, D₀ = {cutoff:.0f})"
        elif variant == "gaussian_hp":
            res = gaussian_highpass_filter(img, cutoff=cutoff)
            algo = f"Gaussian High-Pass Filter (FFT, D₀ = {cutoff:.0f})"
        else:
            res = gaussian_lowpass_filter(img, cutoff=cutoff)
            algo = f"Gaussian Low-Pass Filter (FFT, D₀ = {cutoff:.0f})"

    elif goal == "segment":
        if variant == "edge_fill":
            edge_t = int(params.get("edge_threshold", 55))
            res = edge_based_segmentation(img, edge_threshold=edge_t)
            algo = f"Edge-Based Segmentation + BFS Hole Filling (T = {edge_t})"
        elif variant == "knn":
            n_seg = int(params.get("n_segments", 4))
            res = knn_color_segmentation(img, n_segments=n_seg, k_neighbors=5)
            algo = f"KNN Color Segmentation ({n_seg} regions, K = 5 neighbors)"
        else:
            # Smart decision: RGB images benefit from KNN Color Segmentation;
            # grayscale images use Edge-Based Segmentation + Hole Filling
            if img.ndim == 3 and np.std(img[:, :, 0].astype(float) - img[:, :, 2].astype(float)) > 8.0:
                n_seg = int(params.get("n_segments", 4))
                res = knn_color_segmentation(img, n_segments=n_seg, k_neighbors=5)
                algo = f"Auto Selected: KNN Color Segmentation ({n_seg} color regions, K = 5)"
            else:
                edge_t = int(params.get("edge_threshold", 55))
                res = edge_based_segmentation(img, edge_threshold=edge_t)
                algo = f"Auto Selected: Edge-Based Segmentation + Hole Filling"

    else:
        raise ValueError(f"Unsupported goal: {goal}")

    info = {
        "algorithm": algo,
        "output_mode": "Grayscale" if res.ndim == 2 else "RGB",
        "dimensions": f"{res.shape[1]} × {res.shape[0]} px",
        "mean_intensity": round(float(np.mean(res)), 1),
    }
    return res, info
