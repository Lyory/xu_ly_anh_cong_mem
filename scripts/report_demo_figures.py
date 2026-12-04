"""Hình minh họa cho báo cáo: 3 ảnh test (cong + bóng, mờ, nhiễu) qua 3 chế độ và các thuật toán từng bước.

    python -m scripts.report_demo_figures            # chỉ lưu hình vào report/figures/demo/
    python -m scripts.report_demo_figures --show     # lưu hình rồi mở cửa sổ tổng quan

Ảnh Jung (ảnh 2, 3) trong bộ dữ liệu gốc bị lộn ngược nên được xoay 180° trước khi xử lý cho dễ đọc;
GT được xoay theo nên PSNR/SSIM không đổi ý nghĩa.
"""
import argparse
import textwrap
from pathlib import Path
import warnings
import cv2
import matplotlib
import numpy as np
from matplotlib.patches import Rectangle
from src.classical.binarize import render_scan_style
from src.classical.deblur import deblur, gaussian_psf, unsharp_mask
from src.classical.denoise import denoise
from src.classical.detect_document import detect_document, rectify_document
from src.classical.edge_detection import detect_edges
from src.classical.frequency import fft_spectrum, motion_psf
from src.classical.preprocess import preprocess
from src.classical.scan import rectify_paper, whiten_paper
from src.classical.shadow_removal import estimate_background, remove_shadow
from src.diagnose import _analysis_gray, auto_plan
from src.metrics import psnr, ssim
from src.pipeline import DocRestorer, _scan_dewarper
from src.utils import read_rgb
from scripts.tune_shadow import gain_compensate

SAMPLES = [
    {"key": "anh1_cong_bong", "title": "Ảnh 1 – DocUNet 1_1\n(giấy cong + bóng đổ, ảnh chụp thật)",
     "input": "data/test/warp_docunet/input/1_1 copy.png", "target": "data/test/warp_docunet/target/1.png",
     "aligned": False, "rotate": False},
    {"key": "anh2_mo", "title": "Ảnh 2 – Jung rect_4\n(mờ chuyển động 9 px)",
     "input": "data/test/motion_blur/input/rect_4.png", "target": "data/test/motion_blur/target/rect_4.png",
     "aligned": True, "rotate": True},
    {"key": "anh3_nhieu", "title": "Ảnh 3 – Jung rect_34\n(nhiễu Gaussian σ = 15)",
     "input": "data/test/gaussian_noise/input/rect_34.png", "target": "data/test/gaussian_noise/target/rect_34.png",
     "aligned": True, "rotate": True},
]
SKIPPED_NAMES = {"preprocess": "tiền xử lý", "dewarp": "nắn dòng chữ", "scan_style": "Magic Color",
                 "perspective": "tách giấy", "deskew": "chỉnh nghiêng"}
MODES = {"classical": "Chế độ Cổ điển", "scan": "Chế độ Quét tài liệu màu", "auto": "Chế độ Tự động"}


def load(sample, which):
    image = read_rgb(sample[which])
    return np.rot90(image, 2).copy() if sample["rotate"] else image


def score(image, target):
    """PSNR bù sáng / SSIM khi ảnh ra còn cùng kích thước GT (các bước hình học không cắt ảnh).

    GT Jung có giấy xám (~220) còn ảnh ra làm trắng giấy (~250), nên PSNR thô chủ yếu đo độ phơi sáng.
    Bù sáng = nhân mỗi kênh để trung bình khớp GT (như scripts/tune_shadow.py).
    """
    if target is None or image.shape != target.shape:
        return ""
    compensated = gain_compensate(image.astype(np.float64), target).round().astype(np.uint8)
    return f"PSNR* {psnr(compensated, target):.2f} dB · SSIM {ssim(image, target):.3f}"


def describe_auto(meta):
    """Diễn giải quyết định của chế độ Tự động thành một dòng ngắn."""
    plan, parts = meta["auto"], []
    geometry = meta.get("paper_geometry")
    if geometry:
        parts.append("tách giấy + UVDoc" if geometry.get("text_dewarper") == "uvdoc" else "tách giấy theo mép")
    if plan["denoise"]:
        parts.append(f"nhiễu σ≈{plan['scores']['noise_sigma']:.0f} → {plan['denoise']}")
    sharpen = plan["sharpen"]
    if sharpen and sharpen["method"] == "wiener":
        detail = {"motion": f"L={sharpen.get('length', 0):.0f}px θ={sharpen.get('angle', 0):.0f}°",
                  "disk": f"r={sharpen.get('radius', 0):.1f}", "gaussian": "σ=1.5"}[sharpen["psf"]]
        parts.append(f"mờ {plan['blur']} ({detail}) → Wiener")
    return "Tự phát hiện: " + "; ".join(parts or ["ảnh tốt, không cần khử nhiễu hay làm nét"])


def stage_label(stage, mode, meta):
    plan = meta.get("auto")
    if stage == "perspective":
        geometry = meta.get("paper_geometry")
        if geometry:
            return "Tách giấy + lưới mép + UVDoc" if geometry.get("text_dewarper") == "uvdoc" else "Tách giấy + lưới mép giấy"
        return "Homography 4 góc (Canny)"
    if stage == "deskew":
        return f"Chỉnh nghiêng Hough ({meta.get('deskew_angle', 0):+.1f}°)"
    if stage == "denoise":
        return f"Khử nhiễu ({plan['denoise'] if plan else 'bilateral'})"
    if stage == "deblur":
        if plan and plan["sharpen"] and plan["sharpen"]["method"] == "wiener":
            return f"Giải chập Wiener (PSF {plan['sharpen']['psf']})"
        return "Unsharp mask (a=0,6)" if mode == "classical" else "Unsharp mask nhẹ (a=0,28)"
    if stage == "shadow":
        return "Khử bóng: chia nền" if mode == "classical" else "Làm trắng giấy (whiten_paper)"
    return {"input": "Ảnh đầu vào", "preprocess": "Tiền xử lý (resize)", "dewarp": "Nắn dòng chữ (đa thức bậc 2)",
            "scan_style": "Kiểu xuất Magic Color"}[stage]


def detail_box(target, size):
    """Góc trên trái của ô vuông nhiều chi tiết chữ nhất trong GT, dùng cho khung phóng to."""
    lap = np.abs(cv2.Laplacian(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), cv2.CV_32F))
    energy = cv2.boxFilter(lap, -1, (size, size))
    half = size // 2
    energy[:half], energy[-half:], energy[:, :half], energy[:, -half:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(energy), energy.shape)
    return x - half, y - half


def show(ax, image, title=None, xlabel=None, cmap=None):
    ax.imshow(image, cmap=cmap)
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)


def blank(ax, text=""):
    ax.axis("off")
    ax.text(.5, .5, text, ha="center", va="center", fontsize=9, wrap=True, transform=ax.transAxes)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=170)
    print(out / name)


def figure_overview(plt, runs, out):
    """Cửa sổ tổng quan: hàng = ảnh, cột = đầu vào | 3 chế độ | tham chiếu."""
    fig, axes = plt.subplots(len(runs), 5, figsize=(17, 5.2 * len(runs)))
    for row, (sample, image, target, results) in zip(axes, runs):
        show(row[0], image, "Ảnh đầu vào" if row is axes[0] else None, score(image, target if sample["aligned"] else None))
        row[0].set_ylabel(sample["title"], fontsize=11)
        for ax, (mode, name) in zip(row[1:4], MODES.items()):
            result = results[mode]
            info = f"{result['metadata']['elapsed_seconds']:.1f} s"
            metric = score(result["image"], target if sample["aligned"] else None)
            info += f" · {metric}" if metric else ""
            if mode == "auto":
                info += "\n" + describe_auto(result["metadata"])
            show(ax, result["image"], name if row is axes[0] else None, info)
        show(row[4], target, None, "GT sạch" if sample["aligned"] else "Bản scan phẳng (tham khảo, không căn pixel)")
        if row is axes[0]:
            row[4].set_title("Ảnh tham chiếu", fontsize=10)
    fig.suptitle("So sánh ba chế độ khôi phục trên ba ảnh test\n"
                 "(PSNR* = PSNR sau khi bù độ sáng toàn cục theo GT; ảnh Jung đã xoay 180° cho dễ đọc)", fontsize=13)
    save(fig, out, "01_tong_quan_che_do.png")
    return fig


def figure_steps(plt, sample, results, out):
    """Các bước trung gian của từng chế độ; bước không làm đổi ảnh được ghi chú thay vì vẽ."""
    rows = []
    for mode in MODES:
        meta, steps, skipped, previous = results[mode]["metadata"], [], [], None
        for stage, picture in results[mode]["intermediates"].items():
            if previous is not None and picture.shape == previous.shape and np.array_equal(picture, previous):
                skipped.append(stage)
                continue
            steps.append((stage_label(stage, mode, meta), picture))
            previous = picture
        rows.append((mode, steps, skipped))
    cols = max(len(steps) for _, steps, _ in rows)
    fig, axes = plt.subplots(3, cols, figsize=(2.6 * cols, 3.9 * 3), squeeze=False)
    for ax_row, (mode, steps, skipped) in zip(axes, rows):
        for i, ax in enumerate(ax_row):
            if i < len(steps):
                show(ax, steps[i][1], f"{i + 1}. {steps[i][0]}")
            else:
                blank(ax)
        names = [SKIPPED_NAMES.get(stage, stage) for stage in skipped]
        note = "\n" + textwrap.fill(f"(không làm đổi ảnh: {', '.join(names)})", 42) if skipped else ""
        ax_row[0].set_ylabel(MODES[mode] + note, fontsize=9)
    fig.suptitle(f"Các bước xử lý – {sample['title'].splitlines()[0]}", fontsize=13)
    save(fig, out, f"02_cac_buoc_{sample['key']}.png")


def figure_edges(plt, image, out):
    small = preprocess(image, 900)
    methods = [("sobel", "Sobel"), ("prewitt", "Prewitt"), ("scharr", "Scharr"),
               ("laplacian", "Laplacian"), ("log", "LoG (σ=1,4)"), ("canny", "Canny")]
    fig, axes = plt.subplots(1, 7, figsize=(19, 4.6))
    show(axes[0], small, "Ảnh đầu vào")
    for ax, (method, name) in zip(axes[1:], methods):
        show(ax, detect_edges(small, method), name, "ngưỡng Otsu" if method != "canny" else "trễ 40/120", cmap="gray")
    fig.suptitle("Phát hiện biên – Ảnh 1 (bước tìm mép tài liệu)", fontsize=13)
    save(fig, out, "03_phat_hien_bien.png")


def figure_geometry(plt, image, results, out):
    pre = preprocess(image, 2600)
    fig, axes = plt.subplots(1, 6, figsize=(20, 5.4))
    show(axes[0], pre, "Ảnh đầu vào")
    corners = detect_document(pre)
    if corners is None:
        blank(axes[1], "Canny + approxPolyDP:\nkhông tìm được tứ giác ≥ 20 % ảnh\n(giấy cong, mép bị che)\n→ chế độ Cổ điển\nchuyển sang tách giấy")
        axes[1].set_title("Homography 4 góc", fontsize=10)
    else:
        show(axes[1], rectify_document(pre, corners)[0], "Homography 4 góc (Canny)")
    page, _ = rectify_paper(pre, None)
    show(axes[2], page, "GrabCut + lưới theo 4 mép cong")
    uvdoc, geometry = rectify_paper(pre, _scan_dewarper("cpu"))
    accepted = geometry.get("text_dewarper") == "uvdoc"
    show(axes[3], uvdoc, "Lưới mép + UVDoc", "UVDoc được nhận" if accepted else "UVDoc bị loại (không có lợi)")
    classical = results["classical"]
    show(axes[4], classical["intermediates"]["deskew"],
         f"Cổ điển: + Hough ({classical['metadata']['deskew_angle']:+.1f}°)")
    show(axes[5], classical["intermediates"]["dewarp"], "Cổ điển: + nắn dòng chữ")
    fig.suptitle("Nắn hình học – Ảnh 1: mỗi thuật toán cho trang phẳng đến đâu", fontsize=13)
    save(fig, out, "04_nan_hinh_hoc.png")


def figure_shadow(plt, results, out):
    page = results["auto"]["intermediates"]["perspective"]
    background = estimate_background(page, kernel_ratio=.035, dilate_size=5)
    panels = [(page, "Trang đã nắn (còn bóng)"), (background, "Nền ước lượng\n(giãn nở + trung vị)"),
              (remove_shadow(page, "divide"), "Chia nền I / L"),
              (remove_shadow(page, "homomorphic"), "Lọc đồng hình (FFT)"),
              (remove_shadow(page, "frequency"), "Theo tần số (tháp Laplacian)"),
              (whiten_paper(page), "Làm trắng giấy (chế độ Quét)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(20, 5.6))
    for ax, (picture, name) in zip(axes, panels):
        show(ax, picture, name)
    fig.suptitle("Khử bóng – Ảnh 1: cùng một trang qua các thuật toán", fontsize=13)
    save(fig, out, "05_khu_bong.png")


def figure_with_zoom(plt, panels, target, title, out, name):
    """Hàng trên: toàn ảnh kèm PSNR/SSIM; hàng dưới: vùng chữ phóng to (khung đỏ)."""
    size = min(target.shape[:2]) // 4
    x, y = detail_box(target, size)
    fig, axes = plt.subplots(2, len(panels), figsize=(2.75 * len(panels), 7.6), height_ratios=(1.45, 1))
    for i, (picture, label) in enumerate(panels):
        metric = score(picture, target) if picture is not target else ""
        show(axes[0, i], picture, f"{label}\n{metric}" if metric else label)
        axes[0, i].add_patch(Rectangle((x, y), size, size, fill=False, color="red", lw=1.5))
        show(axes[1, i], picture[y:y + size, x:x + size])
    fig.suptitle(title + "\n(PSNR* = PSNR sau khi bù độ sáng toàn cục theo GT)", fontsize=13)
    save(fig, out, name)


def figure_denoise(plt, image, target, out):
    panels = [(image, "Đầu vào nhiễu")]
    for method, label in [("mean", "Trung bình 3×3"), ("gaussian", "Gaussian 3×3"), ("median", "Trung vị 3×3"),
                          ("bilateral", "Song phương"), ("nlm", "Non-local means"), ("wiener", "Wiener thích nghi")]:
        panels.append((denoise(image, method), label))
    panels.append((target, "GT sạch"))
    figure_with_zoom(plt, panels, target, "Khử nhiễu – Ảnh 3: mỗi bộ lọc cho ảnh ra thế nào", out, "06_khu_nhieu.png")


def figure_deblur(plt, image, target, out):
    sharpen = auto_plan(image)["sharpen"]
    psf = motion_psf(sharpen["length"], sharpen["angle"])
    panels = [(image, "Đầu vào mờ"), (unsharp_mask(image, .6), "Unsharp a=0,6\n(Cổ điển)"),
              (unsharp_mask(image, .28), "Unsharp a=0,28\n(Quét)"),
              (deblur(image, "wiener", psf=gaussian_psf(9, 1.5), balance=.02), "Wiener, PSF Gaussian\n(sai loại mờ)"),
              (deblur(image, "wiener", psf=psf, balance=sharpen["balance"]), "Wiener, PSF chuyển động\n(Tự động)"),
              (deblur(image, "richardson_lucy", psf=psf), "Richardson–Lucy\nPSF chuyển động"),
              (target, "GT sạch")]
    figure_with_zoom(plt, panels, target, "Khử mờ – Ảnh 2: mỗi thuật toán cho ảnh ra thế nào", out, "07_khu_mo.png")

    # Cepstrum: cùng công thức với src.diagnose.cepstrum_analysis, vẽ ra để thấy chấm âm do vệt rung.
    gray = _analysis_gray(image).astype(np.float32)
    gray -= gray.mean()
    tile = 256
    window = np.outer(np.hanning(tile), np.hanning(tile))
    spectra = [np.log(np.abs(np.fft.fft2(gray[r:r + tile, c:c + tile] * window)) ** 2 + 1e-3)
               for r in range(0, gray.shape[0] - tile + 1, tile // 2) for c in range(0, gray.shape[1] - tile + 1, tile // 2)]
    cepstrum = np.fft.fftshift(np.real(np.fft.ifft2(np.mean(spectra, 0))))[tile // 2 - 30:tile // 2 + 31, tile // 2 - 30:tile // 2 + 31]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    show(axes[0], fft_spectrum(target), "Phổ FFT ảnh sạch", cmap="magma")
    show(axes[1], fft_spectrum(image), "Phổ FFT ảnh mờ\n(các vạch tối song song)", cmap="magma")
    show(axes[2], np.clip(cepstrum, np.percentile(cepstrum, 1), np.percentile(cepstrum, 99)),
         f"Cepstrum (±30 px quanh tâm)\nchấm tối ⇒ L≈{sharpen['length']:.1f}px, θ≈{sharpen['angle']:.0f}°", cmap="gray")
    show(axes[3], psf, "PSF chuyển động ước lượng\ndùng cho Wiener", cmap="gray")
    fig.suptitle("Chế độ Tự động nhận dạng mờ chuyển động bằng cepstrum – Ảnh 2", fontsize=13)
    save(fig, out, "07b_cepstrum_psf.png")


def figure_styles(plt, results, out):
    stages = list(results["auto"]["intermediates"])
    before = results["auto"]["intermediates"][stages[stages.index("scan_style") - 1]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6))
    for ax, (style, label) in zip(axes, [("magic-color", "Magic Color (giữ màu)"), ("soft-bw", "Soft B/W (xám, gamma)"),
                                         ("sauvola", "Sauvola (nhị phân)")]):
        show(ax, render_scan_style(before, style), label)
    fig.suptitle("Ba kiểu xuất – Ảnh 1 (chế độ Tự động)", fontsize=13)
    save(fig, out, "08_kieu_xuat.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("report/figures/demo"))
    parser.add_argument("--show", action="store_true", help="Mở cửa sổ tổng quan sau khi lưu hình")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    warnings.filterwarnings("ignore", category=UserWarning)
    args.output.mkdir(parents=True, exist_ok=True)

    runs = []
    for sample in SAMPLES:
        image, target = load(sample, "input"), load(sample, "target")
        results = {mode: DocRestorer(mode, max_size=1800 if mode == "classical" else 2600).restore(image)
                   for mode in MODES}
        runs.append((sample, image, target, results))
    overview = figure_overview(plt, runs, args.output)
    for sample, _, _, results in runs:
        figure_steps(plt, sample, results, args.output)
    (_, curved, _, curved_results), (_, blurred, blur_gt, _), (_, noisy, noise_gt, _) = runs
    figure_edges(plt, curved, args.output)
    figure_geometry(plt, curved, curved_results, args.output)
    figure_shadow(plt, curved_results, args.output)
    figure_denoise(plt, noisy, noise_gt, args.output)
    figure_deblur(plt, blurred, blur_gt, args.output)
    figure_styles(plt, curved_results, args.output)
    if args.show:
        for number in plt.get_fignums():
            if number != overview.number:
                plt.close(number)
        plt.show()


if __name__ == "__main__":
    main()
