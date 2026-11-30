"""Các phép lọc tuyến tính và hình thái học cơ bản, viết trực tiếp theo công thức."""

import numpy as np


def convolve2d(img, kernel):
    """Tích chập 2D (I * K)(x, y) = Σ K(i, j) · I(x − i, y − j), biên phản xạ."""
    kernel = np.asarray(kernel, np.float32)[::-1, ::-1]
    kh, kw = kernel.shape
    source = img.astype(np.float32)
    pad = ((kh//2, kh-1-kh//2), (kw//2, kw-1-kw//2)) + ((0, 0),) * (source.ndim-2)
    padded = np.pad(source, pad, mode="reflect")
    height, width = source.shape[:2]
    output = np.zeros_like(source)
    for dy in range(kh):
        for dx in range(kw):
            if kernel[dy, dx]:
                output += kernel[dy, dx] * padded[dy:dy+height, dx:dx+width]
    return output


def separable_convolve(img, row_kernel, column_kernel):
    """Tích chập tách được: lọc theo trục ngang rồi theo trục dọc."""
    row_kernel = np.asarray(row_kernel, np.float32).reshape(1, -1)
    column_kernel = np.asarray(column_kernel, np.float32).reshape(-1, 1)
    return convolve2d(convolve2d(img, row_kernel), column_kernel)


def _to_dtype(values, dtype):
    """Làm tròn và kẹp về [0, 255] khi ảnh gốc là uint8."""
    if dtype == np.uint8:
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)
    return values.astype(dtype)


def gaussian_kernel(size, sigma):
    """Nhân Gaussian một chiều G(x) = exp(−x² / 2σ²), chuẩn hóa tổng bằng 1."""
    x = np.arange(size, dtype=np.float64) - (size-1) / 2
    kernel = np.exp(-x*x / (2*sigma*sigma))
    return (kernel / kernel.sum()).astype(np.float32)


def gaussian_filter(img, sigma, size=None):
    """Làm mượt Gaussian; khi không cho kích thước, bán kính nhân lấy bằng 3σ."""
    if size is None:
        size = int(round(sigma * 6 + 1)) | 1
    kernel = gaussian_kernel(size, sigma)
    return _to_dtype(separable_convolve(img, kernel, kernel), img.dtype)


def gaussian_filter1d(signal, sigma):
    """Làm mượt tín hiệu một chiều bằng nhân Gaussian cắt tại 4σ."""
    radius = int(4 * sigma + .5)
    kernel = gaussian_kernel(2*radius+1, sigma).astype(np.float64)
    padded = np.pad(np.asarray(signal, np.float64), radius, mode="symmetric")
    return np.convolve(padded, kernel, mode="valid")


def median_filter1d(signal, size):
    """Thay mỗi mẫu bằng trung vị của size mẫu lân cận."""
    signal = np.asarray(signal)
    radius = size // 2
    padded = np.pad(signal, (radius, size-1-radius), mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    return np.median(windows, axis=-1).astype(signal.dtype)


def box_mean(values, window):
    """Trung bình cửa sổ vuông bằng hiệu hai tổng tích lũy trên từng trục."""
    radius = window // 2
    for axis in (0, 1):
        # Với tổng tiền tố S, tổng của w mẫu từ i là S[i+w] - S[i].
        rows = np.swapaxes(values, 0, axis)
        pad = ((radius, radius),) + ((0, 0),) * (rows.ndim-1)
        padded = np.pad(rows, pad, mode="symmetric")
        prefix = np.zeros((len(padded)+1,) + rows.shape[1:], dtype=np.float64)
        np.cumsum(padded, axis=0, dtype=np.float64, out=prefix[1:])
        values = np.swapaxes(prefix[window:] - prefix[:-window], 0, axis)
    return (values / (window * window)).astype(np.float32)


def mean_filter(img, size=3):
    """Lọc trung bình: mỗi điểm ảnh bằng trung bình cộng cửa sổ size×size."""
    return _to_dtype(box_mean(img, size), img.dtype)


def _rank_filter(img, shape, reduce, fill):
    """Lấy max/min trên cửa sổ chữ nhật, tách thành hai lượt theo hàng và cột."""
    output = img
    for axis, size in enumerate(shape):
        rows = np.moveaxis(output, axis, 0)
        pad = ((size//2, size-1-size//2),) + ((0, 0),) * (rows.ndim-1)
        padded = np.pad(rows, pad, mode="constant", constant_values=fill)
        windows = [padded[i:i+len(rows)] for i in range(size)]
        output = np.moveaxis(reduce.reduce(windows), 0, axis)
    return output


def dilate(img, shape):
    """Giãn nở với phần tử cấu trúc chữ nhật: (I ⊕ B)(x) = max I(x + b)."""
    return _rank_filter(img, shape, np.maximum, 0)


def erode(img, shape):
    """Co với phần tử cấu trúc chữ nhật: (I ⊖ B)(x) = min I(x + b)."""
    return _rank_filter(img, shape, np.minimum, 255)


def morphological_close(img, shape):
    """Đóng = giãn nở rồi co; lấp khe hẹp giữa các vùng sáng."""
    return erode(dilate(img, shape), shape)


def morphological_open(img, shape):
    """Mở = co rồi giãn nở; xóa điểm sáng nhỏ hơn phần tử cấu trúc."""
    return dilate(erode(img, shape), shape)
