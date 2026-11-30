import cv2
import numpy as np
from src.classical.filters import convolve2d, gaussian_filter, separable_convolve

METHODS = ("sobel", "prewitt", "scharr", "laplacian", "log", "canny")
# Nhân đạo hàm trung tâm dạng tích chập: (I * D)(x) = I(x+1) − I(x−1).
DERIVATIVE = np.float32([1, 0, -1])
LAPLACIAN = np.float32([[0, 1, 0], [1, -4, 1], [0, 1, 0]])


def gray_float(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)


def _separable_gradients(img, smooth):
    """Tính Gx, Gy: đạo hàm theo một trục, làm mượt theo trục còn lại."""
    gray = gray_float(img)
    return separable_convolve(gray, DERIVATIVE, smooth), separable_convolve(gray, smooth, DERIVATIVE)


def sobel_gradients(img):
    """Gradient Sobel, nhân làm mượt [1, 2, 1] / 8."""
    return _separable_gradients(img, np.float32([1, 2, 1]) / 8)


def prewitt_gradients(img):
    """Gradient Prewitt, nhân làm mượt [1, 1, 1] / 6."""
    return _separable_gradients(img, np.float32([1, 1, 1]) / 6)


def scharr_gradients(img):
    """Gradient Scharr, nhân [3, 10, 3] / 32 giảm sai lệch theo hướng."""
    return _separable_gradients(img, np.float32([3, 10, 3]) / 32)


GRADIENTS = {"sobel": sobel_gradients, "prewitt": prewitt_gradients, "scharr": scharr_gradients}


def gradients(img, method="sobel"):
    """Chọn toán tử gradient theo tên."""
    if method not in GRADIENTS:
        raise ValueError(f"Gradient operator must be sobel/prewitt/scharr: {method}")
    return GRADIENTS[method](img)


def laplacian_filter(img):
    """Đạo hàm bậc hai ∇²I = I(x+1) + I(x−1) + I(y+1) + I(y−1) − 4I(x, y)."""
    return convolve2d(gray_float(img), LAPLACIAN)


def laplacian_of_gaussian(img, sigma=1.4):
    """Làm mượt Gaussian trước để Laplacian bớt nhạy với nhiễu."""
    return laplacian_filter(gaussian_filter(gray_float(img), sigma))


def _non_maximum_suppression(magnitude, gx, gy):
    """Giữ điểm cực đại theo hướng gradient, lượng tử hóa về 0°, 45°, 90°, 135°."""
    padded = np.pad(magnitude, 1)
    h, w = magnitude.shape

    def neighbor(dy, dx):
        return padded[1+dy:1+dy+h, 1+dx:1+dx+w]

    ax, ay = np.abs(gx), np.abs(gy)
    horizontal = ay < ax * np.tan(np.pi/8)
    vertical = ay > ax * np.tan(3*np.pi/8)
    same_sign = gx * gy > 0
    keep = np.where(horizontal, (magnitude > neighbor(0, -1)) & (magnitude >= neighbor(0, 1)),
           np.where(vertical, (magnitude > neighbor(-1, 0)) & (magnitude >= neighbor(1, 0)),
           np.where(same_sign, (magnitude > neighbor(-1, -1)) & (magnitude >= neighbor(1, 1)),
                    (magnitude > neighbor(-1, 1)) & (magnitude >= neighbor(1, -1)))))
    return keep


def canny_edges(img, low=40, high=120):
    """Canny: làm mượt, gradient Sobel, triệt tiêu phi cực đại và ngưỡng trễ hai mức."""
    gray = gaussian_filter(gray_float(img).astype(np.uint8), 1, size=5).astype(np.float32)
    gx, gy = (8 * g for g in sobel_gradients(gray))
    magnitude = np.abs(gx) + np.abs(gy)
    candidates = (magnitude > low) & _non_maximum_suppression(magnitude, gx, gy)
    strong = candidates & (magnitude > high)
    # Ngưỡng trễ: giữ các nhánh biên yếu liên thông 8 hướng với ít nhất một điểm mạnh.
    _, labels = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=8)
    keep = np.isin(labels, labels[strong])
    return np.where(keep & candidates, 255, 0).astype(np.uint8)


def otsu_threshold(gray):
    """Chọn ngưỡng cực đại phương sai giữa hai lớp σb²(t) = (μT·ω − μ)² / [ω(1 − ω)]."""
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probability = histogram / histogram.sum()
    omega = np.cumsum(probability)
    mu = np.cumsum(probability * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1]*omega - mu)**2 / (omega * (1-omega))
    return int(np.nanargmax(np.nan_to_num(between, nan=-1)))


def edge_response(img, method="canny"):
    """Trả độ lớn đáp ứng biên của toán tử được chọn."""
    gray = gray_float(img)
    if method in GRADIENTS:
        gx, gy = gradients(gray, method)
        return np.hypot(gx, gy)
    if method == "canny":
        return canny_edges(gray).astype(np.float32)
    if method == "laplacian":
        return np.abs(laplacian_filter(gray))
    if method == "log":
        return np.abs(laplacian_of_gaussian(gray))
    raise ValueError(f"Unknown edge operator: {method}")


def detect_edges(img, method="canny"):
    """Tạo bản đồ biên nhị phân; các toán tử ngoài Canny dùng ngưỡng Otsu."""
    response = edge_response(img, method)
    if method == "canny":
        return response.astype(np.uint8)
    maximum = float(response.max())
    normalized = (response * 255 / max(maximum, 1e-6)).astype(np.uint8)
    return np.where(normalized > otsu_threshold(normalized), 255, 0).astype(np.uint8)


def sharpness(img):
    """Mean normalized Sobel magnitude; noise and contrast also affect this score."""
    return float(edge_response(img, "sobel").mean() / 255)


def gradient_orientation(img):
    """Dominant gradient normal in degrees modulo 180 (not guaranteed blur angle)."""
    gx, gy = gradients(img)
    magnitude = np.hypot(gx, gy)
    angles = np.mod(np.degrees(np.arctan2(gy, gx)), 180)
    histogram, _ = np.histogram(angles, bins=180, range=(0, 180), weights=magnitude)
    return float(np.argmax(histogram))


def orientation_estimates(img):
    """Sobel hints only: text layout can confound both skew and motion direction."""
    gx, gy = gradients(img)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180)
    # Near-vertical normals of near-horizontal strokes give small text slopes.
    selected = (angle >= 75) & (angle <= 105) & (magnitude > 5)
    text_angle = float(np.average(angle[selected]-90, weights=magnitude[selected])) if selected.any() else 0.
    return {"textline_angle_sobel": text_angle,
            "motion_angle_gradient_heuristic": (gradient_orientation(img)+90) % 180}
