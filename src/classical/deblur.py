import numpy as np
from src.classical.filters import gaussian_filter, gaussian_kernel

PAD = 16


def unsharp_mask(image, amount, sigma=1.1):
    """Làm nét theo I + a × (I − Gσ * I), với Gσ * I là ảnh đã làm mượt."""
    smooth = gaussian_filter(image, sigma)
    pixels = image.astype(np.float32)
    sharpened = pixels + amount * (pixels - smooth)
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)


def disk_psf(radius):
    """PSF mờ mất nét: đĩa đồng nhất bán kính `radius` px, tổng bằng 1."""
    half = int(np.ceil(radius))
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    kernel = (x * x + y * y <= radius * radius).astype(np.float32)
    return kernel / kernel.sum()


def gaussian_psf(size=5, sigma=1.2):
    """Tạo hàm lan truyền điểm Gaussian hai chiều từ tích của hai nhân một chiều."""
    kernel = gaussian_kernel(size, sigma)
    return np.outer(kernel, kernel)


def _optical_transfer(psf, shape):
    """Đặt tâm PSF tại gốc tọa độ rồi biến đổi Fourier thành hàm truyền H."""
    kernel = np.zeros(shape, np.float32)
    kh, kw = psf.shape
    kernel[:kh, :kw] = psf
    return np.fft.fft2(np.roll(kernel, (-(kh//2), -(kw//2)), axis=(0, 1)))


def wiener_deconvolution(plane, psf, balance=.02):
    """Khử mờ Wiener trong miền tần số: F = G · H* / (|H|² + K)."""
    otf = _optical_transfer(psf, plane.shape)
    return np.fft.ifft2(np.fft.fft2(plane) * otf.conj() / (np.abs(otf)**2 + balance)).real


def richardson_lucy_deconvolution(plane, psf, iterations=12):
    """Lặp Richardson–Lucy: f ← f · [(g / (f * h)) * h̃], h̃ là PSF lật."""
    otf = _optical_transfer(psf, plane.shape)
    estimate = np.maximum(plane, 1e-4)
    for _ in range(iterations):
        blurred = np.fft.ifft2(np.fft.fft2(estimate) * otf).real
        relative = plane / np.maximum(blurred, 1e-5)
        # Tích chập với PSF lật tương ứng nhân với liên hợp phức của H.
        estimate = estimate * np.fft.ifft2(np.fft.fft2(relative) * otf.conj()).real
    return estimate


def deblur(img, method="unsharp", psf=None, iterations=12, balance=.02):
    """Khử mờ bằng mặt nạ làm nét, bộ lọc Wiener hoặc lặp Richardson–Lucy."""
    if method == "unsharp":
        return unsharp_mask(img, amount=.6)
    if method not in {"wiener", "richardson_lucy"}:
        raise ValueError(f"Unknown deblur method: {method}")
    psf = gaussian_psf() if psf is None else np.asarray(psf, np.float32)
    if psf.ndim != 2 or psf.sum() <= 0 or balance <= 0 or iterations < 1:
        raise ValueError("Invalid PSF, balance or iterations")
    psf = psf / psf.sum()
    # Đệm phản xạ để phép tích chập vòng của FFT không kéo nội dung mép đối diện vào.
    source = np.pad(img.astype(np.float32) / 255, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
    result = np.empty_like(source)
    for ch in range(3):
        if method == "wiener":
            result[..., ch] = wiener_deconvolution(source[..., ch], psf, balance)
        else:
            result[..., ch] = richardson_lucy_deconvolution(source[..., ch], psf, iterations)
    return (np.clip(result[PAD:-PAD, PAD:-PAD], 0, 1) * 255).astype(np.uint8)
