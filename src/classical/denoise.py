import cv2
import numpy as np
from src.classical.filters import box_mean, gaussian_filter, mean_filter

METHODS = ("mean", "gaussian", "median", "bilateral", "nlm", "wiener")


def median_filter(img, size=3):
    """Lọc trung vị: mỗi điểm ảnh bằng trung vị của size×size lân cận."""
    radius = size // 2
    pad = ((radius, radius), (radius, radius)) + ((0, 0),) * (img.ndim-2)
    padded = np.pad(img, pad, mode="reflect")
    height, width = img.shape[:2]
    stack = np.stack([padded[dy:dy+height, dx:dx+width] for dy in range(size) for dx in range(size)])
    middle = len(stack) // 2
    return np.partition(stack, middle, axis=0)[middle]


def bilateral_filter(img, diameter=5, sigma_color=25., sigma_space=3.):
    """Lọc song phương: trọng số exp(−d²/2σs²) · exp(−‖ΔI‖²/2σc²), giữ biên chữ."""
    source = img.astype(np.float32)
    radius = diameter // 2
    padded = np.pad(source, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    height, width = img.shape[:2]
    total = np.zeros_like(source)
    weights = np.zeros(source.shape[:2] + (1,), np.float32)
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if dy*dy + dx*dx > radius*radius:
                continue
            neighbor = padded[radius+dy:radius+dy+height, radius+dx:radius+dx+width]
            color = np.sum((neighbor-source)**2, axis=2, keepdims=True)
            weight = np.exp(-(dy*dy+dx*dx) / (2*sigma_space**2) - color / (2*sigma_color**2))
            total += weight * neighbor
            weights += weight
    return np.clip(np.rint(total / weights), 0, 255).astype(np.uint8)


def wiener_filter(img, size=3):
    """Wiener không gian thích nghi: m + max(σ² − ν², 0)/σ² · (I − m), ν² là nhiễu trung bình."""
    source = img.astype(np.float32)
    mean = box_mean(source, size)
    variance = np.maximum(box_mean(source**2, size)-mean**2, 0)
    noise = np.mean(variance, axis=(0, 1), keepdims=True)
    gain = np.maximum(variance-noise, 0) / np.maximum(variance, 1e-6)
    return np.clip(mean + gain*(source-mean), 0, 255).astype(np.uint8)


def non_local_means_filter(img, h=7.):
    """Khử nhiễu Non-Local Means của OpenCV, trung bình các patch giống nhau."""
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def denoise(img, method="bilateral", size=3, **params):
    """Chọn bộ lọc khử nhiễu theo tên phương pháp; params truyền cho bilateral/NLM (chế độ auto đặt theo σ)."""
    if size < 3 or size % 2 != 1:
        raise ValueError("Filter size must be odd and >= 3")
    if method == "mean":
        return mean_filter(img, size)
    if method == "gaussian":
        return gaussian_filter(img, .8, size)
    if method == "median":
        return median_filter(img, size)
    if method == "bilateral":
        return bilateral_filter(img, **params)
    if method == "nlm":
        return non_local_means_filter(img, **params)
    if method == "wiener":
        return wiener_filter(img, size)
    raise ValueError(f"Unknown denoiser: {method}")
