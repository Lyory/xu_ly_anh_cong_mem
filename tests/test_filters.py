"""So sánh các bộ lọc tự viết với cài đặt tham chiếu của OpenCV/SciPy."""
import cv2
import numpy as np
import pytest
from scipy import ndimage
from src.classical.binarize import clahe, gaussian_adaptive_threshold
from src.classical.denoise import bilateral_filter, median_filter
from src.classical.edge_detection import canny_edges, laplacian_filter, otsu_threshold, sobel_gradients
from src.classical.filters import (dilate, erode, gaussian_filter, gaussian_filter1d,
                                   mean_filter, median_filter1d)


@pytest.fixture
def photo():
    rng = np.random.default_rng(0)
    image = np.full((96, 128, 3), 200, np.uint8)
    cv2.putText(image, "Filter 42", (4, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 40, 60), 2)
    noise = rng.normal(0, 12, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def test_gaussian_matches_opencv(photo):
    for sigma in (.8, 1.8, 3):
        reference = cv2.GaussianBlur(photo, (0, 0), sigma)
        assert np.abs(gaussian_filter(photo, sigma).astype(int) - reference).max() <= 1


def test_mean_and_median_match_opencv(photo):
    inner = np.s_[2:-2, 2:-2]
    assert np.abs(mean_filter(photo, 3)[inner].astype(int) - cv2.blur(photo, (3, 3))[inner]).max() <= 1
    assert np.array_equal(median_filter(photo, 3)[inner], cv2.medianBlur(photo, 3)[inner])


def test_bilateral_close_to_opencv(photo):
    difference = np.abs(bilateral_filter(photo).astype(int) - cv2.bilateralFilter(photo, 5, 25, 3))
    # OpenCV dùng khoảng cách màu L1, công thức chuẩn dùng L2 nên chỉ so sánh trung bình.
    assert difference.mean() < 3


def test_gradients_and_laplacian_match_opencv(photo):
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = sobel_gradients(gray)
    np.testing.assert_allclose(gx, cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8), atol=1e-3)
    np.testing.assert_allclose(gy, cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8), atol=1e-3)
    np.testing.assert_allclose(laplacian_filter(gray), cv2.Laplacian(gray, cv2.CV_32F), atol=1e-3)


def test_otsu_and_canny_match_opencv(photo):
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    assert otsu_threshold(gray) == int(cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)[0])
    ours = canny_edges(gray) > 0
    reference = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 40, 120) > 0
    assert (ours & reference).sum() / (ours | reference).sum() > .9


def test_clahe_and_adaptive_threshold_close_to_opencv(photo):
    # Ô đủ lớn như ảnh trang thật; với ô rất nhỏ OpenCV làm tròn ngưỡng cắt về số nguyên.
    page = cv2.resize(photo, (640, 480))
    lab = cv2.cvtColor(page, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(2., (8, 8)).apply(lab[..., 0])
    reference = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    assert np.abs(clahe(page).astype(int) - reference).mean() < 1.5
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    expected = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    assert np.mean(gaussian_adaptive_threshold(gray, 31, 8) != expected) < .01


def test_morphology_matches_opencv(photo):
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((5, 3), np.uint8)
    assert np.array_equal(dilate(gray, (5, 3)), cv2.dilate(gray, kernel, borderValue=0))
    assert np.array_equal(erode(gray, (5, 3)), cv2.erode(gray, kernel, borderValue=255))


def test_signal_filters_match_scipy():
    signal = np.random.default_rng(1).normal(size=200)
    np.testing.assert_allclose(gaussian_filter1d(signal, 3.2), ndimage.gaussian_filter1d(signal, 3.2), atol=1e-6)
    np.testing.assert_array_equal(median_filter1d(signal, 9), ndimage.median_filter(signal, size=9))
