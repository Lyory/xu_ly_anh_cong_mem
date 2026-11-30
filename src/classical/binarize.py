import cv2
import numpy as np
from src.classical.filters import box_mean, gaussian_filter

SCAN_STYLES = ("magic-color", "soft-bw", "sauvola")


def _clahe_channel(gray, clip_limit, tiles):
    """Cân bằng histogram từng ô có giới hạn rồi nội suy song tuyến giữa các ô."""
    h, w = gray.shape
    th, tw = -(-h // tiles), -(-w // tiles)
    padded = np.pad(gray, ((0, th*tiles-h), (0, tw*tiles-w)), mode="reflect")
    blocks = padded.reshape(tiles, th, tiles, tw).transpose(0, 2, 1, 3).reshape(tiles*tiles, -1)
    area = th * tw
    histogram = np.stack([np.bincount(block, minlength=256) for block in blocks]).astype(np.float64)
    # Cắt histogram tại ngưỡng và chia đều phần dư cho 256 mức xám.
    limit = max(1., clip_limit * area / 256)
    excess = np.maximum(histogram-limit, 0).sum(axis=1, keepdims=True)
    histogram = np.minimum(histogram, limit) + excess / 256
    lut = np.clip(np.rint(np.cumsum(histogram, axis=1) * 255 / area), 0, 255).reshape(tiles, tiles, 256)

    def neighbors(length, step):
        position = np.arange(length) / step - .5
        first = np.floor(position).astype(int)
        return np.clip(first, 0, tiles-1), np.clip(first+1, 0, tiles-1), (position-first).astype(np.float32)

    y0, y1, wy = neighbors(h, th)
    x0, x1, wx = neighbors(w, tw)
    top = lut[y0[:, None], x0, gray]*(1-wx) + lut[y0[:, None], x1, gray]*wx
    bottom = lut[y1[:, None], x0, gray]*(1-wx) + lut[y1[:, None], x1, gray]*wx
    return np.rint(top*(1-wy[:, None]) + bottom*wy[:, None]).astype(np.uint8)


def clahe(img, clip_limit=2., tiles=8):
    """Tăng tương phản cục bộ (CLAHE) trên kênh sáng L của ảnh Lab."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = _clahe_channel(lab[..., 0], clip_limit, tiles)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gaussian_adaptive_threshold(gray, size=31, offset=8):
    """Đánh dấu mực tại điểm tối hơn trung bình Gaussian cục bộ trừ offset."""
    sigma = .3 * ((size-1) * .5 - 1) + .8
    mean = gaussian_filter(gray, sigma, size).astype(np.int16)
    return np.where(gray.astype(np.int16) <= mean - offset, 255, 0).astype(np.uint8)


def sauvola_threshold(img, window=31, k=.2, max_threshold=None):
    """Tách mực bằng ngưỡng Sauvola T = m × [1 + k × (s/128 − 1)]."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    window = min(window | 1, (min(gray.shape) - 1) | 1)
    mean = box_mean(gray, window)
    variance = box_mean(gray * gray, window) - mean**2
    threshold = mean * (1 + k * (np.sqrt(np.maximum(variance, 0)) / 128 - 1))
    if max_threshold is not None:
        threshold = np.minimum(threshold, max_threshold)
    return cv2.cvtColor(np.where(gray > threshold, 255, 0).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def remove_edge_marks(image):
    """Xóa cụm mực nhỏ sát mép, giữ các đường kẻ dài và nội dung bên trong."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 210))
    x, y, w, h, area = stats.T
    edge = ((x < .026*width) | (x+w > .974*width) |
            (y < .020*height) | (y+h > .980*height))
    compact = (w < .15*width) & (h < .15*height) & (area < .001*width*height)
    remove = edge & compact
    remove[0] = False
    output = image.copy()
    output[remove[labels]] = 255
    return output


def render_scan_style(image, style, clean_edges=False):
    """Xuất ảnh màu, ảnh xám theo đường cong gamma hoặc ảnh nhị phân Sauvola."""
    if style == "soft-bw":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        tone = np.clip((gray-24)/224, 0, 1)**1.15
        image = cv2.cvtColor(np.rint(tone*255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif style == "sauvola":
        window = max(35, round(.04*min(image.shape[:2])) | 1)
        image = sauvola_threshold(image, window, k=.16, max_threshold=222)
    elif style != "magic-color":
        raise ValueError(f"Unknown scan style: {style}")
    return remove_edge_marks(image) if clean_edges else image
