"""Chương 2: phân tích đặc trưng và mô hình suy giảm trên dữ liệu thật, kèm thống kê trên tập phân tích.

Tập phân tích = tập tune OSR (237 cặp ảnh bóng / GT, data/tune/shadow_osr), cùng các suy giảm tổng hợp sinh từ GT
bằng đúng các hàm của scripts/make_test_sets.py. Phần hình học dùng DocUNet (data/test/warp_docunet) và bmap của
tập warp tổng hợp chỉ để mô tả, không dò tham số nào trên đó.

    python -m scripts.report_ch2_analysis      # hình: report/figures/ch2/, bảng: report/tables/ch2/
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts.make_test_sets import SETS, disk, salt_pepper
from src.classical.dewarp_classic import textline_curves
from src.classical.edge_detection import otsu_threshold
from src.classical.frequency import motion_psf
from src.classical.paper_segmentation import segment_central_paper
from src.diagnose import (AUTO_THRESHOLDS, _analysis_gray, cepstrum_analysis, edge_sharpness, impulse_percent,
                          noise_sigma)
from src.utils import image_files, read_rgb

TUNE = Path("data/tune/shadow_osr")
FIG, TAB = Path("report/figures/ch2"), Path("report/tables/ch2")
SAMPLE = "011_011.jpg"
DOCUNET = Path("data/test/warp_docunet")


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)
    print(FIG / name)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def off(ax, title=None):
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def radial_energy(values):
    """Phần năng lượng phổ (bỏ DC) nằm trong bán kính r, r tính theo chu kỳ/pixel; trả (r, tích lũy)."""
    h, w = values.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2((values - values.mean()) * window))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    radius = np.hypot(fx, fy).ravel()
    order = np.argsort(radius)
    cumulative = np.cumsum(power.ravel()[order])
    return radius[order], cumulative / cumulative[-1]


def energy_radius(values, fraction):
    radius, cumulative = radial_energy(values)
    return float(radius[np.searchsorted(cumulative, fraction)])


def illumination(image, target):
    """Trường chiếu sáng L = I / R ước lượng từ cặp ảnh bóng / GT (kênh xám), làm trơn trung vị để bỏ nét chữ."""
    ratio = (gray(image).astype(np.float32) + 1) / (gray(target).astype(np.float32) + 1)
    return cv2.medianBlur(np.clip(ratio, 0, 2).astype(np.float32), 5)


def dominant_period(profile):
    """Chu kỳ trội (px) của profile chiếu: đỉnh tự tương quan đầu tiên sau độ trễ 0."""
    p = profile - profile.mean()
    corr = np.correlate(p, p, "full")[len(p) - 1:]
    corr /= max(corr[0], 1e-9)
    for lag in range(4, len(corr) - 1):
        if corr[lag] > corr[lag - 1] and corr[lag] >= corr[lag + 1] and corr[lag] > .2:
            return lag, float(corr[lag])
    return 0, 0.


# ------------------------------------------------------------ thống kê ----
def _stats_job(name):
    image, target = read_rgb(TUNE / "input" / name), read_rgb(TUNE / "target" / name)
    g = gray(target)
    t = otsu_threshold(g)
    ink = g <= t
    rows_period, rows_strength = dominant_period(ink.mean(1))
    cols_period, cols_strength = dominant_period(ink.mean(0))
    period = rows_period if rows_strength >= cols_strength else cols_period
    light = illumination(image, target)
    log_l, log_r = np.log(light + 1e-3), np.log(g.astype(np.float32) + 1)
    return {"image": name, "paper_level": float(np.percentile(g, 90)), "ink_level": float(np.percentile(g, 5)),
            "otsu_threshold": t, "ink_fraction": float(ink.mean()),
            "edge_density": float((cv2.Canny(g, 50, 150) > 0).mean()), "line_period_px": period,
            "shadow_min_L": float(np.percentile(light, 2)), "shadow_area": float((light < .8).mean()),
            "logL_r90": energy_radius(log_l, .90), "logR_r90": energy_radius(log_r, .90),
            "logL_r99": energy_radius(log_l, .99), "logR_r99": energy_radius(log_r, .99),
            "clean_noise_sigma": noise_sigma(g)}


def _noise_job(name):
    """Bộ ước lượng σ Immerkær và tỉ lệ điểm xung so với mức nhiễu thật, trên một ảnh GT OSR."""
    clean = read_rgb(TUNE / "target" / name).astype(np.float32)
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    rows = []
    for sigma in [0, 2, 5, 10, 15, 20, 30]:
        noisy = np.clip(np.rint(clean + rng.normal(0, sigma, clean.shape)), 0, 255).astype(np.uint8)
        rows.append({"image": name, "kind": "gaussian", "level": sigma, "estimate": noise_sigma(_analysis_gray(noisy))})
    for amount in [0, .005, .01, .02, .05]:
        noisy = salt_pepper(clean.astype(np.uint8), rng, amount)
        rows.append({"image": name, "kind": "salt_pepper", "level": amount * 100,
                     "estimate": impulse_percent(_analysis_gray(noisy))})
    return rows


def _blur_job(name):
    clean = read_rgb(TUNE / "target" / name).astype(np.float32)
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    rows = []
    for kind in ["clean", "gaussian_blur", "defocus_blur", "motion_blur"]:
        image = clean if kind == "clean" else SETS[kind][1](clean, rng)
        image = np.clip(image, 0, 255).astype(np.uint8)
        g = _analysis_gray(image)
        cep = cepstrum_analysis(g)
        rows.append({"image": name, "kind": kind, "edge_sharpness": edge_sharpness(g), "motion_spot": cep["spot"],
                     "motion_length": cep["motion_length"], "ring_minimum": cep["ring_minimum"]})
    return rows


def describe(rows, columns):
    return [{"đặc trưng": c, "trung bình": float(np.mean([r[c] for r in rows])),
             "độ lệch chuẩn": float(np.std([r[c] for r in rows])),
             "P5": float(np.percentile([r[c] for r in rows], 5)),
             "trung vị": float(np.median([r[c] for r in rows])),
             "P95": float(np.percentile([r[c] for r in rows], 95))} for c in columns]


# ----------------------------------------------------------------- hình ----
def fig_structure(stats):
    target = read_rgb(TUNE / "target" / SAMPLE)
    g = gray(target)
    t = otsu_threshold(g)
    ink = g <= t
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].imshow(target), off(axes[0, 0], "(a) Ảnh tài liệu sạch (GT OSR 011_011)")
    axes[0, 1].hist(g.ravel(), 256, range=(0, 256), color="0.3", log=True)
    axes[0, 1].axvline(t, color="r", ls="--", label=f"ngưỡng Otsu = {t}")
    axes[0, 1].axvline(np.percentile(g, 90), color="tab:green", label=f"giấy (P90) = {np.percentile(g, 90):.0f}")
    axes[0, 1].axvline(np.percentile(g, 5), color="tab:blue", label=f"mực (P5) = {np.percentile(g, 5):.0f}")
    axes[0, 1].set(title="(b) Histogram mức xám (thang log): hai mode giấy / mực", xlabel="mức xám", ylabel="số pixel")
    axes[0, 1].legend(fontsize=8)
    profile = ink.mean(1)
    period, _ = dominant_period(profile)
    axes[0, 2].plot(profile, np.arange(len(profile)), color="k", lw=.8)
    axes[0, 2].invert_yaxis()
    axes[0, 2].set(title=f"(c) Profile chiếu ngang: dòng chữ tuần hoàn, chu kỳ ≈ {period} px",
                   xlabel="tỉ lệ pixel mực theo hàng", ylabel="hàng y")
    axes[1, 0].imshow(cv2.Canny(g, 50, 150), cmap="gray"), off(axes[1, 0], "(d) Biên Canny: tập trung ở nét chữ")
    blocks = cv2.resize(ink.astype(np.float32), (g.shape[1] // 16, g.shape[0] // 16), interpolation=cv2.INTER_AREA)
    im = axes[1, 1].imshow(blocks, cmap="magma")
    off(axes[1, 1], "(e) Mật độ mực theo khối 16×16: phân bố không gian")
    fig.colorbar(im, ax=axes[1, 1], fraction=.03)
    axes[1, 2].hist([s["ink_fraction"] * 100 for s in stats], 25, color="tab:blue", alpha=.8)
    axes[1, 2].set(title=f"(f) Tỉ lệ pixel mực trên {len(stats)} ảnh GT OSR", xlabel="% pixel mực", ylabel="số ảnh")
    fig.suptitle("2.1 Đặc trưng cấu trúc ảnh tài liệu", fontsize=13)
    save(fig, "2_1_cau_truc.png")


def fig_geometry():
    source = DOCUNET / "input" / "1_1 copy.png"
    image, scan = read_rgb(source), read_rgb(DOCUNET / "target" / "1.png")
    small = cv2.resize(image, None, fx=640 / max(image.shape[:2]), fy=640 / max(image.shape[:2]), interpolation=cv2.INTER_AREA)
    mask = segment_central_paper(small)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    axes[0, 0].imshow(small)
    axes[0, 0].plot(contour[:, 0], contour[:, 1], "r-", lw=1.5)
    quad = cv2.approxPolyDP(contour.reshape(-1, 1, 2), .02 * cv2.arcLength(contour.reshape(-1, 1, 2), True), True).reshape(-1, 2)
    axes[0, 0].plot(*np.vstack([quad, quad[:1]]).T, "y--", lw=1)
    off(axes[0, 0], f"(a) Đường bao giấy (đỏ, GrabCut) và đa giác xấp xỉ\n{len(quad)} đỉnh (vàng): mép cong, không phải tứ giác")
    axes[0, 1].imshow(image)
    for position, offset in textline_curves(image):
        axes[0, 1].plot(np.arange(image.shape[1]), position + offset, lw=1.2)
    off(axes[0, 1], "(b) Dòng chữ khớp đa thức bậc 2 (textline_curves)")
    for ax, picture, label in [(axes[0, 2], scan, "scan phẳng (GT)"), (axes[0, 2], image, "ảnh chụp cong")]:
        g = gray(picture).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        magnitude = np.hypot(gx, gy)
        strong = magnitude > np.percentile(magnitude, 95)
        angles = np.degrees(np.arctan2(gy[strong], gx[strong])) % 180
        ax.hist(angles, 180, range=(0, 180), weights=magnitude[strong], density=True, histtype="step", lw=1.3, label=label)
    axes[0, 2].set(title="(c) Phân bố hướng gradient (trọng số độ lớn)\nscan: đỉnh nhọn ở 0°/90°; ảnh cong: trải rộng",
                   xlabel="hướng gradient (độ)", ylabel="mật độ")
    axes[0, 2].legend(fontsize=8)
    warp = Path("data/test/warp")
    name = image_files(warp / "input")[0].name
    bmap = np.load(warp / "bmap" / Path(name).with_suffix(".npy"))
    h, w = bmap.shape[:2]
    base = np.stack(np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h)), -1)
    displacement = (bmap - base) * [w / 2, h / 2]
    axes[1, 0].imshow(read_rgb(warp / "input" / name)), off(axes[1, 0], f"(d) Ảnh cong tổng hợp ({name}, strength 0,07)")
    step = max(h, w) // 25
    axes[1, 1].imshow(np.hypot(*np.moveaxis(displacement, -1, 0)), cmap="viridis")
    axes[1, 1].quiver(np.arange(0, w, step), np.arange(0, h, step), displacement[::step, ::step, 0],
                      -displacement[::step, ::step, 1], color="w", scale_units="xy", angles="xy", scale=.5)
    off(axes[1, 1], "(e) Trường biến dạng ngược d(x,y) = bmap − lưới đồng nhất\n(màu: độ lớn px, mũi tên ×2)")
    curvature = Path("report/tables/ch5/curvature_docunet.csv")
    if curvature.exists():
        rows = list(csv.DictReader(curvature.open(encoding="utf-8")))
        for config, color in [("scan phẳng (GT)", "tab:green"), ("input", "tab:red")]:
            values = [float(r["curvature_px"]) for r in rows if r["config"] == config]
            axes[1, 2].hist(values, 25, range=(0, 12), alpha=.6, color=color,
                            label=f"{config}: trung vị {np.median(values):.2f} px (n={len(values)})")
        axes[1, 2].set(title="(f) Độ cong dòng chữ trên DocUNet", xlabel="độ lệch dòng so với đường thẳng (px @ rộng 1000)",
                       ylabel="số ảnh")
        axes[1, 2].legend(fontsize=8)
    else:
        axes[1, 2].axis("off")
        axes[1, 2].text(.5, .5, "Chạy report_experiments curvature trước", ha="center")
    fig.suptitle("2.2 Đặc trưng biến dạng hình học", fontsize=13)
    save(fig, "2_2_hinh_hoc.png")


def fig_illumination(stats):
    image, target = read_rgb(TUNE / "input" / SAMPLE), read_rgb(TUNE / "target" / SAMPLE)
    light = illumination(image, target)
    # Hàng cắt qua biên bóng rõ nhất: L thay đổi nhiều nhất theo chiều ngang (bỏ 10 % mép trên/dưới).
    margin = light.shape[0] // 10
    row = margin + int(np.argmax(np.ptp(light[margin:-margin], axis=1)))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes[0, 0].imshow(image), axes[0, 0].axhline(row, color="r", lw=1), off(axes[0, 0], "(a) Ảnh có bóng I (OSR 011_011)")
    im = axes[0, 1].imshow(light, cmap="gray", vmin=0, vmax=1.2)
    fig.colorbar(im, ax=axes[0, 1], fraction=.03), off(axes[0, 1], "(b) Trường chiếu sáng L = I / R (trơn từng mảng)")
    axes[0, 2].plot(gray(image)[row], lw=.7, label="I (ảnh bóng)")
    axes[0, 2].plot(gray(target)[row], lw=.7, alpha=.7, label="R (GT)")
    axes[0, 2].plot(light[row] * np.percentile(gray(target), 90), lw=2, label="L × mức giấy")
    axes[0, 2].set(title="(c) Intensity profile dọc hàng đỏ", xlabel="cột x", ylabel="mức xám")
    axes[0, 2].legend(fontsize=8)
    log_l, log_r = np.log(light + 1e-3), np.log(gray(target).astype(np.float32) + 1)
    for ax, values, label in [(axes[1, 0], log_l, "log L"), (axes[1, 1], log_r, "log R")]:
        window = np.outer(np.hanning(values.shape[0]), np.hanning(values.shape[1]))
        spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((values - values.mean()) * window))))
        ax.imshow(spectrum, cmap="magma"), off(ax, f"({'d' if label == 'log L' else 'e'}) Phổ biên độ log |F({label})|")
    for values, label in [(log_l, "log L (chiếu sáng)"), (log_r, "log R (nội dung)")]:
        radius, cumulative = radial_energy(values)
        axes[1, 2].plot(radius, cumulative, label=label)
    r90_l = np.median([s["logL_r90"] for s in stats])
    r90_r = np.median([s["logR_r90"] for s in stats])
    axes[1, 2].axvline(r90_l, color="tab:blue", ls=":", label=f"90 % năng lượng log L: r ≤ {r90_l:.3f} (trung vị {len(stats)} ảnh)")
    axes[1, 2].axvline(r90_r, color="tab:orange", ls=":", label=f"90 % năng lượng log R: r ≤ {r90_r:.3f}")
    axes[1, 2].set(xscale="log", xlim=(1e-3, .7), title="(f) Năng lượng tích lũy theo tần số", xlabel="tần số (chu kỳ/pixel)",
                   ylabel="tỉ lệ năng lượng")
    axes[1, 2].legend(fontsize=7)
    fig.suptitle("2.3 Đặc trưng chiếu sáng và bóng đổ: I = L·R, L tập trung ở tần số thấp", fontsize=13)
    save(fig, "2_3_chieu_sang.png")


def fig_noise(noise_rows):
    clean = read_rgb(TUNE / "target" / SAMPLE)
    rng = np.random.default_rng(0)
    crop = (slice(150, 330), slice(250, 550))
    gaussian = np.clip(np.rint(clean.astype(np.float32) + rng.normal(0, 15, clean.shape)), 0, 255).astype(np.uint8)
    impulse = salt_pepper(clean, rng, .02)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes[0, 0].imshow(gaussian[crop]), off(axes[0, 0], "(a) Nhiễu Gaussian σ = 15")
    residual = gaussian.astype(np.float32) - clean
    x = np.linspace(-60, 60, 200)
    axes[0, 1].hist(residual.ravel(), 121, range=(-60, 60), density=True, color="0.5")
    axes[0, 1].plot(x, np.exp(-x ** 2 / (2 * residual.std() ** 2)) / (residual.std() * np.sqrt(2 * np.pi)), "r",
                    label=f"N(0, {residual.std():.1f}²)")
    axes[0, 1].set(title="(b) Phân bố n = I − R: Gaussian", xlabel="n", ylabel="mật độ"), axes[0, 1].legend(fontsize=8)
    local = np.sqrt(np.maximum(cv2.blur(residual[..., 0] ** 2, (7, 7)) - cv2.blur(residual[..., 0], (7, 7)) ** 2, 0))
    im = axes[0, 2].imshow(local[crop], cmap="viridis")
    fig.colorbar(im, ax=axes[0, 2], fraction=.03), off(axes[0, 2], "(c) Độ lệch chuẩn cục bộ 7×7 của n: đồng đều")
    rows = [r for r in noise_rows if r["kind"] == "gaussian"]
    levels = sorted({r["level"] for r in rows})
    means = [np.mean([r["estimate"] for r in rows if r["level"] == lv]) for lv in levels]
    stds = [np.std([r["estimate"] for r in rows if r["level"] == lv]) for lv in levels]
    axes[0, 3].errorbar(levels, means, stds, marker="o", capsize=3, label="σ ước lượng (Immerkær, bỏ biên)")
    axes[0, 3].plot([0, 30], [0, 30], "k--", lw=.8, label="đúng tuyệt đối")
    axes[0, 3].axhline(AUTO_THRESHOLDS["noise_sigma"], color="r", ls=":", label=f"ngưỡng Auto = {AUTO_THRESHOLDS['noise_sigma']}")
    axes[0, 3].set(title=f"(d) σ ước lượng vs σ thật ({len(rows) // len(levels)} ảnh OSR)", xlabel="σ thật",
                   ylabel="σ ước lượng"), axes[0, 3].legend(fontsize=7)
    axes[1, 0].imshow(impulse[crop]), off(axes[1, 0], "(e) Nhiễu muối tiêu 2 %")
    residual = impulse.astype(np.float32) - clean
    axes[1, 1].hist(residual[residual != 0].ravel(), 101, range=(-255, 255), color="0.5", log=True)
    axes[1, 1].set(title=f"(f) n ≠ 0 chỉ ở {100 * (residual[..., 0] != 0).mean():.1f} % pixel, biên độ lớn",
                   xlabel="n", ylabel="số pixel (log)")
    deviation = np.abs(gray(impulse).astype(np.int16) - cv2.medianBlur(gray(impulse), 3))
    axes[1, 2].imshow(deviation[crop], cmap="gray"), off(axes[1, 2], "(g) |I − median₃ₓ₃(I)|: xung nổi rõ")
    rows = [r for r in noise_rows if r["kind"] == "salt_pepper"]
    levels = sorted({r["level"] for r in rows})
    means = [np.mean([r["estimate"] for r in rows if r["level"] == lv]) for lv in levels]
    stds = [np.std([r["estimate"] for r in rows if r["level"] == lv]) for lv in levels]
    axes[1, 3].errorbar(levels, means, stds, marker="o", capsize=3, label="% điểm xung ước lượng")
    axes[1, 3].plot([0, 5], [0, 5], "k--", lw=.8)
    axes[1, 3].axhline(AUTO_THRESHOLDS["impulse_percent"], color="r", ls=":", label="ngưỡng Auto")
    axes[1, 3].set(title="(h) Tỉ lệ điểm xung ước lượng vs thật", xlabel="% pixel bị xung (thật)", ylabel="ước lượng (%)")
    axes[1, 3].legend(fontsize=7)
    fig.suptitle("2.4 Đặc trưng thống kê của nhiễu", fontsize=13)
    save(fig, "2_4_nhieu.png")


def fig_blur(blur_rows):
    clean = read_rgb(TUNE / "target" / SAMPLE).astype(np.float32)
    rng = np.random.default_rng(3)
    kinds = {"Sạch": (clean, None), "Gaussian σ=1,5": (SETS["gaussian_blur"][1](clean, rng), None),
             "Mất nét r=3": (SETS["defocus_blur"][1](clean, rng), disk(3)),
             "Chuyển động 9 px, 30°": (cv2.filter2D(clean, -1, motion_psf(9, 30), borderType=cv2.BORDER_REFLECT), motion_psf(9, 30))}
    fig, axes = plt.subplots(5, 4, figsize=(15, 17))
    crop = (slice(180, 280), slice(300, 450))
    # Hàng đi qua nét chữ: phương sai lớn nhất trong vùng cắt của ảnh sạch.
    text_row = int(np.argmax(gray(np.clip(clean, 0, 255).astype(np.uint8))[crop].std(1)))
    for col, (label, (image, psf)) in enumerate(kinds.items()):
        image = np.clip(image, 0, 255).astype(np.uint8)
        g = gray(image)
        axes[0, col].imshow(image[crop]), off(axes[0, col], label)
        row = g[crop][text_row].astype(np.float32)
        axes[1, col].plot(row, "k", lw=1), axes[1, col].set_ylim(0, 255)
        axes[1, col].set_title(f"Profile một hàng · sharpness = {edge_sharpness(_analysis_gray(image)):.3f}", fontsize=9)
        magnitude = np.hypot(cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1))
        axes[2, col].imshow(magnitude[crop], cmap="inferno", vmin=0, vmax=600), off(axes[2, col], "|∇I| (Sobel)")
        window = np.outer(np.hanning(256), np.hanning(256))
        tile = g[100:356, 300:556].astype(np.float32)
        axes[3, col].imshow(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((tile - tile.mean()) * window)))), cmap="magma")
        off(axes[3, col], "log |F(I)| (ô 256×256)")
        cep = cepstrum_analysis(_analysis_gray(image))
        tiles = [np.log(np.abs(np.fft.fft2((g[y:y + 256, x:x + 256].astype(np.float32) - g.mean()) * window)) ** 2 + 1e-3)
                 for y in range(0, g.shape[0] - 255, 128) for x in range(0, g.shape[1] - 255, 128)]
        cepstrum = np.fft.fftshift(np.real(np.fft.ifft2(np.mean(tiles, 0))))[128 - 24:128 + 25, 128 - 24:128 + 25]
        axes[4, col].imshow(np.clip(cepstrum, np.percentile(cepstrum, 1), np.percentile(cepstrum, 99)), cmap="gray")
        off(axes[4, col], f"Cepstrum ±24 px · spot = {cep['spot']:.1f}, đáy vòng = {cep['ring_minimum']} px")
        if psf is not None:
            inset = axes[0, col].inset_axes([.72, .62, .26, .36])
            inset.imshow(psf, cmap="gray"), off(inset)
            inset.set_title("PSF", fontsize=7)
    fig.suptitle("2.5 Đặc trưng suy giảm độ sắc nét: g = h * f + n", fontsize=13)
    save(fig, "2_5_do_sac_net.png")
    # Phân bố đặc trưng trên toàn tập phân tích, kèm ngưỡng Auto.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    labels = ["clean", "gaussian_blur", "defocus_blur", "motion_blur"]
    for ax, metric in zip(axes, ["edge_sharpness", "motion_spot"]):
        ax.boxplot([[r[metric] for r in blur_rows if r["kind"] == k] for k in labels], tick_labels=labels)
        ax.axhline(AUTO_THRESHOLDS[metric], color="r", ls="--", label=f"ngưỡng Auto = {AUTO_THRESHOLDS[metric]}")
        ax.set(title=f"{metric} trên {len(blur_rows) // len(labels)} ảnh OSR", ylabel=metric), ax.legend(fontsize=8)
    fig.suptitle("Phân bố đặc trưng độ sắc nét theo loại mờ (tập phân tích)", fontsize=12)
    save(fig, "2_5b_phan_bo_dac_trung_mo.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True), TAB.mkdir(parents=True, exist_ok=True)
    names = [p.name for p in image_files(TUNE / "target")]
    with ProcessPoolExecutor() as pool:
        stats = list(pool.map(_stats_job, names, chunksize=4))
        noise_rows = [r for rows in pool.map(_noise_job, names, chunksize=4) for r in rows]
        blur_rows = [r for rows in pool.map(_blur_job, names, chunksize=4) for r in rows]
    write_csv(TAB / "osr_image_stats.csv", stats)
    write_csv(TAB / "osr_noise_estimator.csv", noise_rows)
    write_csv(TAB / "osr_blur_features.csv", blur_rows)
    summary = describe(stats, ["paper_level", "ink_level", "otsu_threshold", "ink_fraction", "edge_density",
                               "line_period_px", "shadow_min_L", "shadow_area", "logL_r90", "logR_r90", "logL_r99",
                               "logR_r99", "clean_noise_sigma"])
    write_csv(TAB / "osr_stats_summary.csv", summary)
    blur_summary = []
    for kind in ["clean", "gaussian_blur", "defocus_blur", "motion_blur"]:
        items = [r for r in blur_rows if r["kind"] == kind]
        blur_summary.append({"kind": kind, **{f"{m}_{f.__name__}": float(f([r[m] for r in items]))
                                              for m in ["edge_sharpness", "motion_spot", "ring_minimum"]
                                              for f in (np.mean, np.std)},
                             "motion_length_median": float(np.median([r["motion_length"] for r in items]))})
    write_csv(TAB / "osr_blur_summary.csv", blur_summary)
    noise_summary = [{"kind": k, "level": lv, "estimate_mean": float(np.mean(v)), "estimate_std": float(np.std(v))}
                     for k in ["gaussian", "salt_pepper"] for lv in sorted({r["level"] for r in noise_rows if r["kind"] == k})
                     for v in [[r["estimate"] for r in noise_rows if r["kind"] == k and r["level"] == lv]]]
    write_csv(TAB / "osr_noise_summary.csv", noise_summary)
    fig_structure(stats)
    fig_geometry()
    fig_illumination(stats)
    fig_noise(noise_rows)
    fig_blur(blur_rows)


if __name__ == "__main__":
    main()
