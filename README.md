# VisionLab — Digital Image Processing Web Application

A goal-oriented **Digital Image Processing Studio** built with **Python (Flask)**, **pure NumPy**, and a modern darkroom web UI.

Instead of forcing users to memorize mathematical filter names, **VisionLab** lets the user upload any **RGB** or **Grayscale** image (`JPG` / `PNG`), pick the **visual goal** they want, and automatically selects and runs the appropriate image processing algorithm written from scratch in NumPy.

---

## 1. Features & Rubric Coverage

### Core Requirements
- **RGB & Grayscale Upload (`JPG` / `PNG`)**: Drag-and-drop or browse local files, or load one of 4 built-in procedural test scenes (`RGB Objects`, `Dark Scene`, `Hazy Hills`, `Grayscale Rings`). Automatic RGB-to-Grayscale conversion runs whenever a selected filter operates on 2D intensity data.
- **Goal-Oriented Selection + Smart Backend Dispatch**: All 11 project options are available via visual goal cards and a synchronized dropdown menu, paired with an **Apply Filter** button.
- **Side-by-Side Comparison & One-Click Download**: Displays the Original (or Working Input) and Processed Result side by side with live 64-bin luminance histograms, resolution/channel badges, execution time, and a **Download Result** button.
- **100% Custom Pure-NumPy Algorithms**: Every spatial, morphological, clustering/KNN, and 2D FFT frequency filter is implemented from scratch in `algorithms.py` using NumPy arrays and loops — **zero** `cv2`, `scipy.ndimage`, `skimage`, or `PIL.ImageFilter` functions are used (`Pillow` is used strictly to decode/encode file bytes).
- **Modular Functions**: Every algorithm lives in its own dedicated function (e.g., `median_filter(img)`, `sobel_edge_detection(img)`, `butterworth_highpass_sharpen(img)`).

### Bonus Features Included
1. **Interactive Parameter Sliders**: Adjust threshold $T$, brightness bias, gamma $\gamma$, kernel window size ($3\times3$ to $11\times11$), FFT cutoff frequency $D_0$, Butterworth order $n$, sharpening boost, and segmentation region count.
2. **Synthetic Noise Generator**: One-click **+ Salt & Pepper** and **+ Gaussian Noise** buttons let you corrupt an image and immediately test noise removal.
3. **Sequential Filter Chaining**: Click **Use Result for Next Filter** to feed the current output into the next filter step, complete with a live **Active Pipeline** breadcrumb trail, **Undo Step**, and **Reset Original**.

---

## 2. Goal-to-Algorithm Mapping (`algorithms.py`)

| User Chooses (Goal) | Background Algorithm Function(s) | Mathematical Principle |
| :--- | :--- | :--- |
| **Convert to grayscale** | `rgb_to_grayscale(img)` | Luminance weighted sum: $0.299R + 0.587G + 0.114B$ |
| **Black & white (binary)** | `threshold_image(img, threshold=128)` | Global binary thresholding ($255$ if $I \ge T$ else $0$) |
| **Brighter / darker** | `adjust_brightness(img, bias)` | Constant intensity offset + clipping to $[0, 255]$ |
| **Improve contrast** | `contrast_stretching(img)`<br>`histogram_equalization(img)` | Auto-detects narrow dynamic range (linear percentile stretch) vs tonal clustering (CDF histogram equalization) |
| **Fix dark / bright image** | `gamma_correction(img, gamma)` | Power-law transform $s = 255 \cdot (r/255)^\gamma$ (auto-picks $\gamma < 1$ for dark images, $\gamma > 1$ for bright images) |
| **Remove noise** | `median_filter(img, kernel_size)`<br>`average_filter(img, kernel_size)` | Auto-detects extreme impulse spikes for **Median Filter**; uses **Average Filter** for smooth random grain |
| **Blur / smooth** | `average_filter(img)`<br>`gaussian_lowpass_filter(img)`<br>`butterworth_lowpass_filter(img)` | Spatial neighborhood averaging or 2D FFT frequency attenuation |
| **Detect edges** | `sobel_edge_detection(img)`<br>`laplacian_edge_detection(img)` | Custom 2D convolution (`convolve2d`) with $3\times3$ Sobel gradients $\sqrt{G_x^2 + G_y^2}$ or 8-neighbor Laplacian |
| **Sharpen** | `butterworth_highpass_sharpen(img)` | 2D FFT high-frequency emphasis $H_{emp}(u,v) = 1 + k \cdot H_{BHP}(u,v)$ |
| **Frequency filters** | `ideal_lowpass_filter(img)`<br>`ideal_highpass_filter(img)`<br>`gaussian_lowpass_filter(img)`<br>`gaussian_highpass_filter(img)` | `fft2` $\rightarrow$ `fftshift` $\rightarrow$ radial mask $H(u,v)$ $\rightarrow$ `ifftshift` $\rightarrow$ `ifft2` |
| **Separate objects (segmentation)** | `edge_based_segmentation(img)`<br>`fill_holes_binary(mask)`<br>`knn_color_segmentation(img)` | Auto-selects **KNN Color Segmentation** ($K=5$ Euclidean voting in RGB space) for color scenes or **Sobel Edge Closing + BFS Flood-Fill Hole Filling** for grayscale shapes |

---

## 3. Project Structure

```text
.
├── app.py                          # Flask web server, image I/O & REST API routes
├── algorithms.py                   # Pure NumPy custom DIP algorithms & smart goal dispatcher
├── requirements.txt                # Python dependencies (Flask, numpy, Pillow)
├── templates/
│   └── index.html                  # Studio darkroom UI layout
├── static/
│   ├── css/style.css               # Responsive studio styling
│   └── js/app.js                   # Interactive controls, histograms, chaining & API calls
└── tests/
    └── test_algorithms_and_api.py  # Automated unit & API tests for RGB and Grayscale inputs
```

---

## 4. Installation & Running the Web App

### Prerequisites
- Python 3.10+

### Step 1: Install Dependencies
Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

### Step 2: Start the Web Application
```bash
python app.py
```

### Step 3: Open in Browser
Visit:
```text
http://127.0.0.1:5000
```

### Optional: Run Automated Tests
```bash
python -m pytest -v
```
