import io
import numpy as np
import pytest
from PIL import Image

import algorithms as dip
from app import app, generate_sample_image


@pytest.fixture
def sample_rgb():
    return generate_sample_image("shapes_rgb")


@pytest.fixture
def sample_gray():
    return generate_sample_image("grayscale_lab")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_grayscale_formula():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[:, :] = [100, 150, 200]
    gray = dip.rgb_to_grayscale(img)
    expected = round(0.299 * 100 + 0.587 * 150 + 0.114 * 200)
    assert gray.ndim == 2
    assert gray.dtype == np.uint8
    assert np.all(gray == expected)


def test_all_individual_functions_rgb_and_gray(sample_rgb, sample_gray):
    for img in (sample_rgb, sample_gray):
        assert dip.rgb_to_grayscale(img).ndim == 2
        bw = dip.threshold_image(img, threshold=128)
        assert bw.ndim == 2 and set(np.unique(bw)).issubset({0, 255})

        bright = dip.adjust_brightness(img, bias=35)
        assert bright.shape == img.shape and bright.dtype == np.uint8

        stretched = dip.contrast_stretching(img)
        assert stretched.shape == img.shape

        eq = dip.histogram_equalization(img)
        assert eq.shape == img.shape

        gam = dip.gamma_correction(img, gamma=0.7)
        assert gam.shape == img.shape

        med = dip.median_filter(img, kernel_size=3)
        assert med.shape == img.shape

        avg = dip.average_filter(img, kernel_size=3)
        assert avg.shape == img.shape

        sob = dip.sobel_edge_detection(img)
        assert sob.ndim == 2 and sob.shape == img.shape[:2]

        lap = dip.laplacian_edge_detection(img)
        assert lap.ndim == 2 and lap.shape == img.shape[:2]

        sharp = dip.butterworth_highpass_sharpen(img, cutoff=25, order=2, strength=1.2)
        assert sharp.shape == img.shape

        assert dip.ideal_lowpass_filter(img, cutoff=30).shape == img.shape
        assert dip.gaussian_lowpass_filter(img, cutoff=30).shape == img.shape
        assert dip.butterworth_lowpass_filter(img, cutoff=30, order=2).shape == img.shape
        assert dip.ideal_highpass_filter(img, cutoff=20).ndim == 2
        assert dip.gaussian_highpass_filter(img, cutoff=20).ndim == 2

        edge_seg = dip.edge_based_segmentation(img, edge_threshold=50)
        assert edge_seg.shape == img.shape

        knn_seg = dip.knn_color_segmentation(img, n_segments=3, k_neighbors=5)
        assert knn_seg.shape == img.shape


def test_hole_filling_fills_enclosed_ring():
    # Create hollow square ring: exterior 0, ring 1, enclosed interior 0
    ring = np.zeros((20, 20), dtype=bool)
    ring[5:15, 5:15] = True
    ring[8:12, 8:12] = False  # Interior hole!
    filled = dip.fill_holes_binary(ring)
    assert np.all(filled[5:15, 5:15])
    assert not np.any(filled[:5, :])


def test_median_filter_removes_salt_and_pepper(sample_gray):
    noisy = dip.add_salt_and_pepper_noise(sample_gray, amount=0.08)
    cleaned = dip.median_filter(noisy, kernel_size=3)
    err_noisy = np.mean(np.abs(noisy.astype(float) - sample_gray.astype(float)))
    err_clean = np.mean(np.abs(cleaned.astype(float) - sample_gray.astype(float)))
    assert err_clean < err_noisy


def test_flask_endpoints_and_all_11_goals(client, sample_rgb, sample_gray):
    # Index page loads
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"VisionLab" in resp.data

    # Test file upload for both RGB PNG and Grayscale JPG
    for arr, mode, fname in [
        (sample_rgb, "RGB", "test_rgb.png"),
        (sample_gray, "L", "test_gray.jpg"),
    ]:
        buf = io.BytesIO()
        Image.fromarray(arr, mode=mode).save(buf, format="PNG" if fname.endswith(".png") else "JPEG")
        buf.seek(0)
        up = client.post("/api/upload", data={"image": (buf, fname)}, content_type="multipart/form-data")
        assert up.status_code == 200
        up_json = up.get_json()
        img_data_url = up_json["image"]

        # Run all 11 goals on uploaded image
        goals = [
            "grayscale", "binary", "brightness", "contrast", "fix_exposure",
            "denoise", "blur", "edges", "sharpen", "frequency", "segment"
        ]
        for g in goals:
            pr = client.post("/api/process", json={"image": img_data_url, "goal": g, "params": {}})
            assert pr.status_code == 200, f"Goal {g} failed on {fname}"
            body = pr.get_json()
            assert body["result"].startswith("data:image/png;base64,")
            assert "algorithm" in body["meta"]

        # Test noise injection endpoint
        nr = client.post("/api/noise", json={"image": img_data_url, "noise_type": "salt_pepper"})
        assert nr.status_code == 200
