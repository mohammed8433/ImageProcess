"""
Digital Image Processing Studio — Flask Web Application
=======================================================
Provides the web UI and REST API endpoints for:
  - Uploading or loading RGB and Grayscale images (JPG / PNG)
  - Running custom NumPy image processing algorithms based on user goals
  - Adding synthetic noise (Salt & Pepper or Gaussian) to test denoising
  - Chaining multiple filters sequentially and inspecting intensity histograms
"""

import base64
import io
import time
from flask import Flask, jsonify, render_template, request
import numpy as np
from PIL import Image, ImageOps

import algorithms as dip

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

MAX_PROCESSING_DIM = 1200


# ============================================================================
# Image Encoding / Decoding Helpers (PIL used strictly for file I/O)
# ============================================================================

def decode_image_bytes(raw_bytes: bytes, max_dim: int = MAX_PROCESSING_DIM) -> np.ndarray:
    """
    Decode raw JPG/PNG bytes into a 2D (grayscale) or 3D (RGB) uint8 NumPy array.
    """
    pil_img = Image.open(io.BytesIO(raw_bytes))
    pil_img = ImageOps.exif_transpose(pil_img)

    # Downscale very large photos cleanly so interactive NumPy filters remain snappy
    w, h = pil_img.size
    if max_dim and max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

    if pil_img.mode in ("L", "1", "I", "F"):
        gray_pil = pil_img.convert("L")
        return np.array(gray_pil, dtype=np.uint8)

    if pil_img.mode == "LA":
        return np.array(pil_img.convert("L"), dtype=np.uint8)

    rgb_pil = pil_img.convert("RGB")
    arr = np.array(rgb_pil, dtype=np.uint8)

    # If all 3 channels are identical, preserve as RGB or allow RGB handling seamlessly
    return arr


def decode_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 data URL (data:image/png;base64,...) to a NumPy array."""
    if "," in data_url:
        _, b64_part = data_url.split(",", 1)
    else:
        b64_part = data_url
    raw_bytes = base64.b64decode(b64_part)
    return decode_image_bytes(raw_bytes, max_dim=MAX_PROCESSING_DIM)


def encode_data_url(arr: np.ndarray, fmt: str = "PNG") -> str:
    """Encode a 2D or 3D uint8 NumPy array into a base64 PNG data URL."""
    clean = dip.ensure_uint8(arr)
    if clean.ndim == 2:
        pil_img = Image.fromarray(clean, mode="L")
    else:
        pil_img = Image.fromarray(clean, mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def compute_histogram_summary(arr: np.ndarray) -> dict:
    """Compute 64-bin luminance & RGB histograms in pure NumPy for UI visualization."""
    gray = dip.ensure_grayscale(arr)
    lum_hist, _ = np.histogram(gray, bins=64, range=(0, 256))
    lum_norm = (lum_hist / max(1, int(np.max(lum_hist))) * 100.0).round(1).tolist()

    stats = {
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "mode": "Grayscale (1-ch)" if arr.ndim == 2 else "RGB Color (3-ch)",
        "mean": round(float(np.mean(gray)), 1),
        "std": round(float(np.std(gray)), 1),
        "min": int(np.min(gray)),
        "max": int(np.max(gray)),
        "histogram": lum_norm,
    }
    return stats


# ============================================================================
# Built-in Procedural Test Presets (Pure NumPy)
# ============================================================================

def generate_sample_image(preset: str) -> np.ndarray:
    """Create crisp test scenes in pure NumPy so every algorithm can be demoed instantly."""
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]

    if preset == "shapes_rgb":
        # Distinct colored geometric objects ideal for KNN & Edge Segmentation, Edges, Frequency
        img = np.zeros((h, w, 3), dtype=np.float64)
        # Soft studio backdrop gradient
        img[:, :, 0] = 24 + 18 * (yy / h)
        img[:, :, 1] = 29 + 22 * (yy / h)
        img[:, :, 2] = 42 + 28 * (xx / w)

        # Warm coral circle (with inner ring texture to showcase hole filling!)
        d1 = np.sqrt((xx - 175) ** 2 + (yy - 185) ** 2)
        c1 = d1 <= 92
        img[c1] = [239, 98, 82]
        inner_ring = (d1 >= 34) & (d1 <= 52)
        img[inner_ring] = [252, 165, 130]

        # Emerald rounded square object
        sq = (np.abs(xx - 445) <= 85) & (np.abs(yy - 175) <= 85)
        img[sq] = [34, 197, 139]
        sq_core = (np.abs(xx - 445) <= 32) & (np.abs(yy - 175) <= 32)
        img[sq_core] = [16, 135, 95]

        # Golden amber triangle / polygon at bottom center
        tri = (yy >= 285) & (yy <= 435) & (np.abs(xx - 310) <= (yy - 270) * 0.82)
        img[tri] = [245, 184, 65]

        # Crisp cyan accent orb
        d2 = np.sqrt((xx - 145) ** 2 + (yy - 365) ** 2)
        img[d2 <= 54] = [56, 189, 248]

        # Fine checkerboard detail card on bottom right (great for FFT low-pass/high-pass & sharpen)
        card = (xx >= 445) & (xx <= 585) & (yy >= 315) & (yy <= 435)
        checker = (((xx // 12) + (yy // 12)) % 2 == 0)
        img[card & checker] = [226, 232, 240]
        img[card & (~checker)] = [71, 85, 105]
        return dip.ensure_uint8(img)

    if preset == "dark_scene":
        # Under-exposed twilight architectural skyline (ideal for Gamma / Brightness / Contrast)
        img = np.zeros((h, w, 3), dtype=np.float64)
        sky_t = yy / float(h)
        img[:, :, 0] = 14 + 42 * (1 - sky_t) ** 2
        img[:, :, 1] = 18 + 38 * (1 - sky_t)
        img[:, :, 2] = 36 + 58 * (1 - sky_t)

        # Moon / glow
        d_moon = np.sqrt((xx - 500) ** 2 + (yy - 110) ** 2)
        glow = np.exp(-(d_moon ** 2) / (2 * 55.0 ** 2))
        img[:, :, 0] += 70 * glow
        img[:, :, 1] += 68 * glow
        img[:, :, 2] += 55 * glow
        img[d_moon <= 26] = [145, 142, 128]

        # Buildings with lit subtle windows (all compressed into dark intensities 8..85)
        buildings = [
            (40, 210, 130, [18, 22, 32]),
            (160, 155, 115, [24, 28, 40]),
            (265, 125, 135, [20, 25, 36]),
            (390, 185, 110, [26, 30, 44]),
            (490, 225, 120, [16, 20, 30]),
        ]
        rng = np.random.default_rng(42)
        for bx, top_y, bw, col in buildings:
            bmask = (xx >= bx) & (xx < bx + bw) & (yy >= top_y) & (yy < 420)
            img[bmask] = col
            for wy in range(top_y + 16, 405, 22):
                for wx in range(bx + 14, bx + bw - 16, 20):
                    if rng.random() > 0.35:
                        wmask = (xx >= wx) & (xx < wx + 10) & (yy >= wy) & (yy < wy + 12)
                        img[wmask] = [78, 66, 42]

        # Water reflection at bottom
        water = img[419:359:-1, :, :] * 0.72
        img[420:480, :, :] = water
        return dip.ensure_uint8(img)

    if preset == "grayscale_lab":
        # True 2D Grayscale test image (rings, coins, frequency bars, low-contrast gradients)
        gray = np.full((h, w), 38.0, dtype=np.float64)
        gray += 22.0 * np.sin(xx / 45.0) * np.cos(yy / 45.0)

        # Coin/washer disks with interior holes (perfect for Edge Segmentation + Hole Filling & Thresholding)
        centers = [(150, 155, 70, 24, 195), (345, 165, 62, 0, 215), (510, 160, 56, 20, 180),
                   (225, 345, 74, 28, 205), (445, 345, 68, 0, 172)]
        for cx, cy, r_out, r_in, val in centers:
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            ring = (dist <= r_out) & (dist >= r_in)
            # Subtle 3D shading on objects
            shade = val - 0.35 * (dist - r_in)
            gray[ring] = shade[ring]

        return dip.ensure_uint8(gray)

    # Low-contrast hazy landscape
    img = np.zeros((h, w, 3), dtype=np.float64)
    img[:, :, 0] = 105 + 32 * (1 - yy / h)
    img[:, :, 1] = 112 + 30 * (1 - yy / h)
    img[:, :, 2] = 122 + 28 * (1 - yy / h)

    hill1 = yy > (230 + 32 * np.sin(xx / 85.0))
    img[hill1] = [96, 110, 106]
    hill2 = yy > (310 + 26 * np.cos((xx + 80) / 65.0))
    img[hill2] = [84, 98, 92]
    hill3 = yy > (385 + 18 * np.sin((xx + 160) / 50.0))
    img[hill3] = [74, 86, 78]
    d_sun = np.sqrt((xx - 470) ** 2 + (yy - 135) ** 2)
    img[d_sun <= 36] = [154, 148, 136]
    return dip.ensure_uint8(img)


# ============================================================================
# Flask Routes
# ============================================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_image():
    """Accept an uploaded JPG/PNG file and return normalized preview + image stats."""
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded."}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"error": "Please select a JPG or PNG image."}), 400

    try:
        raw = file.read()
        arr = decode_image_bytes(raw)
        return jsonify({
            "image": encode_data_url(arr),
            "stats": compute_histogram_summary(arr),
            "filename": file.filename,
        })
    except Exception as exc:
        return jsonify({"error": f"Could not decode image: {exc}"}), 400


@app.route("/api/sample/<preset>", methods=["GET"])
def load_sample(preset: str):
    """Return one of the built-in pure-NumPy test images."""
    arr = generate_sample_image(preset)
    return jsonify({
        "image": encode_data_url(arr),
        "stats": compute_histogram_summary(arr),
        "filename": f"{preset}.png",
    })


@app.route("/api/process", methods=["POST"])
def process_image():
    """
    Apply a chosen user goal (and optional parameters) to an image.
    Supports both multipart file upload and JSON base64 data URL (for filter chaining).
    """
    t0 = time.perf_counter()
    try:
        if request.is_json:
            payload = request.get_json(force=True)
            img_b64 = payload.get("image")
            if not img_b64:
                return jsonify({"error": "Missing source image data."}), 400
            img = decode_data_url(img_b64)
            goal = payload.get("goal", "grayscale")
            params = payload.get("params", {})
        else:
            if "image" not in request.files:
                return jsonify({"error": "Missing image file."}), 400
            img = decode_image_bytes(request.files["image"].read())
            goal = request.form.get("goal", "grayscale")
            params = dict(request.form)

        result_arr, algo_meta = dip.dispatch_goal(img, goal, params)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return jsonify({
            "result": encode_data_url(result_arr),
            "stats": compute_histogram_summary(result_arr),
            "meta": {
                **algo_meta,
                "elapsed_ms": elapsed_ms,
            },
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/noise", methods=["POST"])
def inject_noise():
    """
    Bonus feature: Add synthetic Salt & Pepper or Gaussian noise to the active image
    so the user can test noise removal filters directly.
    """
    t0 = time.perf_counter()
    try:
        payload = request.get_json(force=True)
        img_b64 = payload.get("image")
        if not img_b64:
            return jsonify({"error": "No image loaded to add noise to."}), 400

        noise_type = payload.get("noise_type", "salt_pepper")
        amount = float(payload.get("amount", 0.06))
        sigma = float(payload.get("sigma", 22.0))

        img = decode_data_url(img_b64)
        if noise_type == "gaussian":
            noisy = dip.add_gaussian_noise(img, sigma=sigma)
            desc = f"Gaussian Noise Added (σ = {sigma:.0f})"
        else:
            noisy = dip.add_salt_and_pepper_noise(img, amount=amount)
            desc = f"Salt & Pepper Noise Added ({amount * 100:.0f}% pixels)"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return jsonify({
            "result": encode_data_url(noisy),
            "stats": compute_histogram_summary(noisy),
            "meta": {
                "algorithm": desc,
                "elapsed_ms": elapsed_ms,
            },
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
