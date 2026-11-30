import cv2
import numpy as np
from src.classical.shadow_removal import estimate_background
from src.classical.dewarp_classic import textline_curves
from src.classical.edge_detection import laplacian_filter, sharpness, gradient_orientation, orientation_estimates


def diagnose(img):
    """Heuristic scores, not calibrated probabilities. High blur_score = sharper."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bg = cv2.cvtColor(estimate_background(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    p10, p90 = np.percentile(bg, [10, 90])
    curves = textline_curves(img)
    curvature = float(np.median([np.ptp(offset) / img.shape[0] for _, offset in curves])) if curves else 0.
    return {"blur_score": float(laplacian_filter(gray).var()),
            "shadow_score": float((p90-p10) / max(p90, 1)),
            "curvature_score": curvature,
            "sharpness_sobel": sharpness(img),
            "gradient_normal_degrees": gradient_orientation(img),
            **orientation_estimates(img),
            "textlines_detected": len(curves)}


def select_modules(scores, blur_threshold=110., shadow_threshold=.12, curvature_threshold=.006):
    """Bật khử bóng, khử mờ, nắn cong khi điểm chẩn đoán vượt ngưỡng."""
    return {"shadow": scores["shadow_score"] > shadow_threshold,
            "deblur": scores["blur_score"] < blur_threshold,
            "dewarp": scores["curvature_score"] > curvature_threshold}


# Ngưỡng của chế độ auto, dò trên tập tune (scripts/tune_auto.py), không dò trên data/test.
AUTO_THRESHOLDS = {"noise_sigma": 6.7, "impulse_percent": 1.1, "edge_sharpness": .042, "motion_spot": 3.6}
# motion_spot: điểm giữa dò được là 3,3, nâng lên 3,6 vì ảnh có bóng thật của OSR (cũng thuộc tập tune) có điểm
# tối đa 3,51. Nội dung tuần hoàn rất đều (chữ lặp y hệt) vẫn có thể bị nhầm thành vệt rung.
# Đáy cepstrum ≥ 5 px là vòng âm của PSF hình đĩa (mờ mất nét, bán kính ≈ (đáy + 1) / 2); nhỏ hơn thì
# không tách được với mờ Gaussian. Wiener: K và σ dò trên ảnh tune bị mờ.
DEFOCUS_MIN_CEPSTRUM = 5
WIENER_GAUSSIAN = {"sigma": 1.5, "balance": .02}
WIENER_DISK_BALANCE = .01
# K = 0,005 tốt nhất trên ảnh tune không nhiễu; chọn 0,01 để bớt khuếch đại nhiễu của ảnh chụp thật.
WIENER_MOTION_BALANCE = .01
_IMMERKAER = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])


def _analysis_gray(img, max_side=1000, return_scale=False):
    """Ảnh xám thu về cạnh dài tối đa 1000 px để chỉ số không phụ thuộc độ phân giải ảnh chụp."""
    scale = min(1., max_side / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return (gray, scale) if return_scale else gray


def noise_sigma(gray):
    """Ước lượng độ lệch chuẩn nhiễu Gaussian (Immerkær 1996), bỏ vùng biên Canny để nét chữ không bị tính là nhiễu."""
    response = np.abs(cv2.filter2D(gray.astype(np.float32), -1, _IMMERKAER))[1:-1, 1:-1]
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
    flat = response[~edges]
    return float(np.sqrt(np.pi / 2) * flat.mean() / 6) if flat.size else 0.


def impulse_percent(gray):
    """Phần trăm điểm cực trị (≤8 hoặc ≥247) lệch trung vị 3×3 quá 60 mức: dấu hiệu nhiễu muối tiêu."""
    deviation = np.abs(gray.astype(np.int16) - cv2.medianBlur(gray, 3))
    return float(((deviation > 60) & ((gray <= 8) | (gray >= 247))).mean() * 100)


def edge_sharpness(gray):
    """Tỉ lệ |Laplacian| / |gradient Sobel| trên 1 % biên mạnh nhất; nhỏ nghĩa là biên trải rộng (ảnh mờ).

    Là tỉ số nên không đổi khi độ tương phản đổi, khác phương sai Laplacian bị bóng làm giảm.
    """
    g = gray.astype(np.float32)
    magnitude = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    strong = magnitude > np.percentile(magnitude, 99)
    if not strong.any():
        return 0.
    return float(np.abs(cv2.Laplacian(g, cv2.CV_32F))[strong].mean() / (magnitude[strong].mean() + 1e-6))


def cepstrum_analysis(gray, tile=256):
    """Nhận dạng PSF mờ bằng cepstrum = IFFT(log |FFT|²) trung bình trên các ô có cửa sổ Hann (Cannon 1976).

    - Mờ chuyển động dài L theo hướng θ tạo một *chấm* âm ở khoảng cách L theo hướng đó:
      `spot` = độ sâu của đáy so với vòng tròn cùng bán kính (tính theo độ lệch chuẩn), kèm độ dài và góc.
    - Mờ mất nét bán kính r tạo một *vòng* âm: đáy của profile trung bình theo vòng nằm ở khoảng 2r − 1.
    Ảnh nhỏ hơn một ô trả các giá trị 0.
    """
    empty = {"spot": 0., "motion_length": 0., "motion_angle": 0., "ring_minimum": 0}
    g = gray.astype(np.float32) - gray.mean()
    h, w = g.shape
    if min(h, w) < tile:
        return empty
    window = np.outer(np.hanning(tile), np.hanning(tile))
    spectra = [np.log(np.abs(np.fft.fft2(g[y:y + tile, x:x + tile] * window)) ** 2 + 1e-3)
               for y in range(0, h - tile + 1, tile // 2) for x in range(0, w - tile + 1, tile // 2)]
    cepstrum = np.fft.fftshift(np.real(np.fft.ifft2(np.mean(spectra, 0))))
    dy, dx = np.mgrid[:tile, :tile] - tile / 2
    radius = np.hypot(dy, dx)
    valid = (radius >= 3) & (radius < 30)
    y, x = np.unravel_index(np.argmin(np.where(valid, cepstrum, np.inf)), cepstrum.shape)
    ring = valid & (np.abs(radius - radius[y, x]) < .75)
    spot = (cepstrum[ring].mean() - cepstrum[y, x]) / (cepstrum[ring].std() + 1e-9)
    bins = radius.astype(int).ravel()
    profile = np.bincount(bins, cepstrum.ravel()) / np.bincount(bins)
    # Góc theo quy ước của motion_psf (trục y ảnh hướng xuống), kiểm chứng sai số ~1° trên ảnh tune.
    angle = (180 - np.degrees(np.arctan2(-dy[y, x], dx[y, x]))) % 180
    return {"spot": float(spot), "motion_length": float(radius[y, x]), "motion_angle": float(angle),
            "ring_minimum": int(np.argmin(profile[3:30])) + 3}


def cepstrum_minimum(gray, tile=256):
    """Bán kính đáy của profile cepstrum theo vòng tròn (xem cepstrum_analysis)."""
    return cepstrum_analysis(gray, tile)["ring_minimum"]


def auto_plan(img, thresholds=AUTO_THRESHOLDS):
    """Chọn khử nhiễu và mức làm nét cho chế độ auto; trả quyết định kèm điểm số để ghi metadata."""
    gray, scale = _analysis_gray(img, return_scale=True)
    scores = {"noise_sigma": noise_sigma(gray), "impulse_percent": impulse_percent(gray),
              "edge_sharpness": edge_sharpness(gray)}
    if scores["impulse_percent"] > thresholds["impulse_percent"]:
        denoise_method = "median"
    elif scores["noise_sigma"] > thresholds["noise_sigma"]:
        denoise_method = "bilateral"
    else:
        denoise_method = None
    light = {"method": "unsharp", "amount": .28, "sigma": 1.1}
    cepstrum = cepstrum_analysis(gray)
    scores.update({"motion_spot": cepstrum["spot"], "cepstrum_minimum": cepstrum["ring_minimum"]})
    # Tham số PSF đo trên ảnh phân tích (≤ 1000 px), đổi về độ phân giải ảnh đang xử lý.
    if cepstrum["spot"] > thresholds["motion_spot"]:
        blur, sharpen = "motion", {"method": "wiener", "psf": "motion", "length": cepstrum["motion_length"] / scale,
                                   "angle": cepstrum["motion_angle"], "balance": WIENER_MOTION_BALANCE}
    elif scores["edge_sharpness"] < thresholds["edge_sharpness"]:
        if cepstrum["ring_minimum"] >= DEFOCUS_MIN_CEPSTRUM:
            blur, sharpen = "defocus", {"method": "wiener", "psf": "disk",
                                        "radius": (cepstrum["ring_minimum"] + 1) / 2 / scale,
                                        "balance": WIENER_DISK_BALANCE}
        else:
            blur, sharpen = "gaussian", {"method": "wiener", "psf": "gaussian", "sigma": WIENER_GAUSSIAN["sigma"] / scale,
                                         "balance": WIENER_GAUSSIAN["balance"]}
    else:
        blur, sharpen = None, light
    return {"scores": scores, "denoise": denoise_method, "blur": blur, "blurry": blur is not None, "sharpen": sharpen}
