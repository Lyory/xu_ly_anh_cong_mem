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
# *_noisy: ngưỡng dùng khi đã phát hiện nhiễu Gaussian. Nhiễu làm độ sắc biên tăng (ảnh mờ bị coi là nét) và
# làm nông chấm cepstrum của mờ chuyển động, nên ảnh nhiễu được chẩn đoán mờ với ngưỡng riêng (xem auto_plan).
# Bản v1 (dò trên từng loại suy giảm ở một mức): {"noise_sigma": 6.7, "impulse_percent": 1.1, "edge_sharpness": .042,
# "motion_spot": 3.6}; bỏ sót nhiễu σ = 5–10 và mờ nhẹ. v2 dò trên đủ ba mức + tập kết hợp của tune.
# motion_spot: dò được 2,89; chọn 3,0 vì từ 2,9 đến 3,4 vẫn báo nhầm 2/237 ảnh bóng thật OSR (tối đa 3,51), còn 3,6
# thì không nhầm ảnh nào nhưng bỏ sót 1/4 số ảnh mờ chuyển động 5 px.
AUTO_THRESHOLDS = {"noise_sigma": 3.3, "impulse_percent": .6, "edge_sharpness": .058, "motion_spot": 3.0,
                   "edge_sharpness_noisy": .056, "motion_spot_noisy": 2.9, "ring_depth": 3.35}
# Immerkær ước lượng thấp hơn σ thật (bỏ vùng biên, bão hòa 255): trên tập tune σ thật / σ ước lượng ≈ 1,39–1,52.
NOISE_CALIBRATION = 1.45
# Lọc song phương thích nghi: σ_color = 2,5·σ̂ (σ̂ đã hiệu chỉnh), đường kính 9. Dò trên tập tune ở σ = 5/10/15/30.
BILATERAL_COLOR_PER_SIGMA = 2.5
BILATERAL_DIAMETER = 9
# NLM chỉ dùng để *phân tích* độ mờ của ảnh nhiễu (không dùng cho ảnh ra): h = 1,2·σ̂ để nhiễu dư không làm tăng độ sắc biên.
ANALYSIS_NLM_PER_SIGMA = 1.2
# Đáy cepstrum ≥ 5 px là vòng âm của PSF hình đĩa (mờ mất nét, bán kính ≈ (đáy + 1) / 2); nhỏ hơn thì
# không tách được với mờ Gaussian. Wiener: K và σ dò trên ảnh tune bị mờ.
DEFOCUS_MIN_CEPSTRUM = 5
WIENER_GAUSSIAN = {"sigma": 1.5, "balance": .02}
# Ảnh không nhiễu bị coi là mờ Gaussian chỉ được giải chập khi độ sắc biên < 0,028: với mờ nhẹ (σ ≈ 1), Wiener PSF
# σ = 1,5 gây ringing nhiều hơn lợi. Dò theo SSIM trung bình trên tune (mờ Gaussian/mất nét ba mức, sạch, JPEG):
# luôn giải chập 0,804; ngưỡng 0,028 → 0,826; 0,025 → 0,826 nhưng bỏ giải chập cả một phần ảnh mờ vừa.
GAUSSIAN_DECONV_SHARPNESS = .028
WIENER_DISK_BALANCE = .01
# K = 0,005 tốt nhất trên ảnh tune không nhiễu; chọn 0,01 để bớt khuếch đại nhiễu của ảnh chụp thật.
WIENER_MOTION_BALANCE = .01
# Ảnh đã khử nhiễu vẫn còn nhiễu dư, nên Wiener dùng K lớn hơn. Dò trên tập combined của tune (SSIM):
# K = 0,02 → 0,542; 0,05 → 0,689; 0,1 → 0,732.
WIENER_NOISY_BALANCE = .1
# Làm nét nhẹ khi không phát hiện mờ (None = không làm nét).
# v1 luôn unsharp (amount 0,28, σ 1,1) khi không thấy mờ; dò trên tune: bỏ đi tốt hơn ở mọi tập
# (ảnh sạch +0,85 dB, JPEG +0,9 dB, bóng +0,7 dB PSNR*), nên v2 không làm nét khi không phát hiện mờ.
LIGHT_SHARPEN = None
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
      `ring_depth` = −đáy / trung bình |profile|: vòng thật của PSF đĩa sâu (≥ 3,4 trên tune), còn mờ Gaussian
      nhẹ hay ảnh nét chỉ có đáy ngẫu nhiên nông (≤ 2,9), vị trí đáy khi đó không mang thông tin.
    Ảnh nhỏ hơn một ô trả các giá trị 0.
    """
    empty = {"spot": 0., "motion_length": 0., "motion_angle": 0., "ring_minimum": 0, "ring_depth": 0.}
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
    minimum = int(np.argmin(profile[3:30])) + 3
    return {"spot": float(spot), "motion_length": float(radius[y, x]), "motion_angle": float(angle),
            "ring_minimum": minimum, "ring_depth": float(-profile[minimum] / (np.abs(profile[3:30]).mean() + 1e-9))}


def cepstrum_minimum(gray, tile=256):
    """Bán kính đáy của profile cepstrum theo vòng tròn (xem cepstrum_analysis)."""
    return cepstrum_analysis(gray, tile)["ring_minimum"]


def bilateral_params(sigma):
    """Tham số lọc song phương theo σ nhiễu ước lượng (Immerkær, chưa hiệu chỉnh)."""
    return {"diameter": BILATERAL_DIAMETER, "sigma_color": max(5., BILATERAL_COLOR_PER_SIGMA * NOISE_CALIBRATION * sigma),
            "sigma_space": BILATERAL_DIAMETER / 2 + .5}


def denoised_for_analysis(gray, sigma):
    """Ảnh xám đã khử nhiễu bằng NLM, chỉ để đo độ sắc biên của ảnh nhiễu."""
    h = max(3., ANALYSIS_NLM_PER_SIGMA * NOISE_CALIBRATION * sigma)
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


def auto_plan(img, thresholds=AUTO_THRESHOLDS):
    """Chọn khử nhiễu và mức làm nét cho chế độ auto; trả quyết định kèm điểm số để ghi metadata.

    Mờ được chẩn đoán trên ảnh *đã khử nhiễu* (trung vị cho nhiễu xung, NLM cho nhiễu Gaussian), với ngưỡng
    riêng khi có nhiễu Gaussian; Wiener khi đó dùng K lớn hơn. Không làm nét khi không thấy mờ (sharpen = None).
    """
    gray, scale = _analysis_gray(img, return_scale=True)
    scores = {"noise_sigma": noise_sigma(gray), "impulse_percent": impulse_percent(gray)}
    denoise_params, analysis = {}, gray
    if scores["impulse_percent"] > thresholds["impulse_percent"]:
        denoise_method, analysis = "median", cv2.medianBlur(gray, 3)
    elif scores["noise_sigma"] > thresholds["noise_sigma"]:
        denoise_method, denoise_params = "bilateral", bilateral_params(scores["noise_sigma"])
        analysis = denoised_for_analysis(gray, scores["noise_sigma"])
    else:
        denoise_method = None
    noisy = denoise_method == "bilateral"
    scores["edge_sharpness"] = edge_sharpness(analysis)
    cepstrum = cepstrum_analysis(gray)
    scores.update({"motion_spot": cepstrum["spot"], "cepstrum_minimum": cepstrum["ring_minimum"],
                   "ring_depth": cepstrum["ring_depth"]})
    spot_threshold = thresholds["motion_spot_noisy" if noisy else "motion_spot"]
    sharp_threshold = thresholds["edge_sharpness_noisy" if noisy else "edge_sharpness"]
    # Tham số PSF đo trên ảnh phân tích (≤ 1000 px), đổi về độ phân giải ảnh đang xử lý.
    if cepstrum["spot"] > spot_threshold:
        blur, sharpen = "motion", {"method": "wiener", "psf": "motion", "length": cepstrum["motion_length"] / scale,
                                   "angle": cepstrum["motion_angle"],
                                   "balance": WIENER_NOISY_BALANCE if noisy else WIENER_MOTION_BALANCE}
    elif scores["edge_sharpness"] < sharp_threshold:
        if cepstrum["ring_minimum"] >= DEFOCUS_MIN_CEPSTRUM and cepstrum["ring_depth"] > thresholds["ring_depth"]:
            blur, sharpen = "defocus", {"method": "wiener", "psf": "disk",
                                        "radius": (cepstrum["ring_minimum"] + 1) / 2 / scale,
                                        "balance": WIENER_NOISY_BALANCE if noisy else WIENER_DISK_BALANCE}
        elif noisy or scores["edge_sharpness"] < GAUSSIAN_DECONV_SHARPNESS:
            blur, sharpen = "gaussian", {"method": "wiener", "psf": "gaussian", "sigma": WIENER_GAUSSIAN["sigma"] / scale,
                                         "balance": WIENER_NOISY_BALANCE if noisy else WIENER_GAUSSIAN["balance"]}
        else:
            blur, sharpen = "gaussian", None
    else:
        blur, sharpen = None, LIGHT_SHARPEN
    return {"scores": scores, "denoise": denoise_method, "denoise_params": denoise_params, "blur": blur,
            "blurry": blur is not None, "sharpen": sharpen}
