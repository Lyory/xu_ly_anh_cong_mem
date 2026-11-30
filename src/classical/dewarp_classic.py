"""Conservative baseline: fit curved text components, interpolate vertical offsets."""
import cv2
import numpy as np
from scipy.interpolate import interp1d
from src.classical.binarize import gaussian_adaptive_threshold
from src.classical.filters import gaussian_filter1d, morphological_close


def text_line_curvature(img, width=1000, strips=20, bands=6, max_shift=10):
    """Đo độ cong dòng chữ (px ở chiều rộng 1000) bằng projection profile và tương quan chéo giữa các dải dọc."""
    scale = width / img.shape[1]
    small = cv2.resize(img, (width, max(bands*16, round(img.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    ink = gaussian_adaptive_threshold(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 31, 12) > 0
    strip_width, band_height = width // strips, ink.shape[0] // bands
    deviations, pairs = [], 0
    for band in range(bands):
        rows = ink[band*band_height:(band+1)*band_height]
        profiles = [gaussian_filter1d(rows[:, s*strip_width:(s+1)*strip_width].mean(axis=1), 2.)
                    for s in range(strips)]
        chain = [0.]
        for left, right in zip(profiles, profiles[1:]):
            if min(left.mean(), right.mean()) < .01:
                # Dải trống (lề, khoảng giữa hai cột) cắt chuỗi; đo riêng từng đoạn có chữ.
                deviations += _chain_deviation(chain)
                chain = [0.]
                continue
            a, b = left - left.mean(), right - right.mean()
            scores = [np.dot(a[max(0, -d):len(a)-max(0, d)], b[max(0, d):len(b)-max(0, -d)])
                      for d in range(-max_shift, max_shift+1)]
            # Độ dịch d có tương quan lớn nhất là độ lệch của dòng chữ giữa hai dải kề nhau.
            chain.append(chain[-1] + int(np.argmax(scores)) - max_shift)
            pairs += 1
        deviations += _chain_deviation(chain)
    return {"curvature_px": float(np.median(deviations)) if deviations else 0., "text_pairs": pairs,
            "ink_fraction": float(ink.mean())}


def _chain_deviation(chain, min_length=5):
    """Khớp đường thẳng cho vị trí dòng theo các dải, trả độ lệch trung vị nếu chuỗi đủ dài."""
    if len(chain) < min_length:
        return []
    x = np.arange(len(chain))
    slope, intercept = np.polyfit(x, chain, 1)
    return [float(np.median(np.abs(np.asarray(chain) - (slope*x + intercept))))]


def textline_curves(img, degree=2):
    """Tìm các dòng chữ dài và khớp đa thức để đo độ cong của từng dòng."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    binary = gaussian_adaptive_threshold(gray, 31, 12)
    h, w = gray.shape
    # Horizontal closing joins characters while preserving separated text lines.
    joined = morphological_close(binary, (3, max(9, w // 35)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    curves = []
    for label in range(1, n):
        x, y, width, height, area = stats[label]
        if width < .3*w or height > .15*h or area < 50:
            continue
        xs, ys = [], []
        for col in range(x, x+width, max(2, w//160)):
            rows = np.flatnonzero((labels[:, col] == label) & (binary[:, col] > 0))
            if len(rows):
                xs.append(col / max(w-1, 1))
                ys.append(np.median(rows))
        if len(xs) < 8:
            continue
        coefficients = np.polyfit(xs, ys, degree)
        residual = np.asarray(ys) - np.polyval(coefficients, xs)
        if np.median(np.abs(residual)) > max(2., height * .25):
            continue
        curve = np.polyval(coefficients, np.linspace(0, 1, w))
        # Preserve the linear slope; rectify curvature only.
        line = np.polyval(np.polyfit(xs, np.polyval(coefficients, xs), 1), np.linspace(0, 1, w))
        offset = curve - line
        if np.max(np.abs(offset)) < .08*h:
            curves.append((float(np.median(line)), offset.astype(np.float32)))
    return sorted(curves, key=lambda item: item[0])


def dewarp_classic(img, degree=2, return_map=False):
    """Nắn cong theo chiều dọc bằng cách nội suy độ lệch giữa các dòng chữ."""
    h, w = img.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    curves = textline_curves(img, degree)
    if len(curves) >= 3:
        positions = [0.] + [p for p, _ in curves] + [float(h-1)]
        offsets = np.stack([np.zeros(w)] + [offset for _, offset in curves] + [np.zeros(w)])
        # Merge duplicate line heights before interpolating.
        positions, indices = np.unique(positions, return_index=True)
        correction = interp1d(positions, offsets[indices], axis=0, bounds_error=False,
                              fill_value=0)(np.arange(h)).astype(np.float32)
        # Avoid folded vertical sampling grids on uncertain detections.
        if np.min(np.diff(y + correction, axis=0)) > .2:
            y += correction
    grid = np.stack([x * 2/(w-1)-1, y * 2/(h-1)-1], -1)
    output = cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (output, grid.astype(np.float32)) if return_map else output
