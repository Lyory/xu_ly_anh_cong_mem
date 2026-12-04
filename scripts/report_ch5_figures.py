"""Chương 5: vẽ hình từ các CSV của scripts/report_experiments.py và các bảng benchmark đã có.

    python -m scripts.report_ch5_figures      # hình: report/figures/ch5/ (bỏ qua hình thiếu CSV)
"""
import ast
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.diagnose import AUTO_THRESHOLDS
from src.utils import read_rgb

TAB, FIG = Path("report/tables/ch5"), Path("report/figures/ch5")
MODES = ["input", "classical", "scan", "auto"]


def load(path):
    path = Path(path)
    if not path.exists():
        print(f"bỏ qua: thiếu {path}")
        return None
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    for row in rows:
        for key, value in row.items():
            if key in ("image", "config", "dataset", "method", "filter", "mode", "metric", "subset"):
                continue  # float("65_1") == 651.0 trong Python: giữ nguyên cột tên
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


def save(fig, name, folder=None):
    folder = folder or FIG
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(folder / name, dpi=170)
    plt.close(fig)
    print(folder / name)


def values(rows, key, **where):
    return [r[key] for r in rows if all(r[k] == v for k, v in where.items()) and r[key] != ""]


def fig_geometry():
    tables = {"Ảnh gốc": "input", "Cổ điển": "classical_geometry", "Quét (hình học)": "scan_geometry",
              "Quét đầy đủ": "scan_full", "UVDoc": "uvdoc"}
    data = {k: load(f"report/tables/docunet/{v}.csv") for k, v in tables.items()}
    curvature = load(TAB / "curvature_docunet.csv")
    if None in data.values():
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, metric, label in [(axes[0], "ms_ssim", "MS-SSIM ↑"), (axes[1], "ld", "LD ↓")]:
        ax.boxplot([[r[metric] for r in rows] for rows in data.values()], tick_labels=list(data), showmeans=True)
        ax.set(title=f"DocUNet: {label} theo từng ảnh", ylabel=label)
        ax.tick_params(axis="x", rotation=15)
    if curvature:
        configs = ["scan phẳng (GT)", "input", "classical", "scan", "auto", "uvdoc (chỉ UVDoc)"]
        axes[2].boxplot([values(curvature, "curvature_px", config=c) for c in configs], tick_labels=configs, showmeans=True)
        axes[2].set(title="Độ cong dòng chữ sau nắn (đặc trưng ch.2)", ylabel="px @ rộng 1000", ylim=(0, 15))
        axes[2].tick_params(axis="x", rotation=20)
    fig.suptitle("5.1 Hiệu chỉnh biến dạng hình học trên 130 ảnh chụp thật DocUNet", fontsize=13)
    save(fig, "5_1_hinh_hoc.png")


def fig_shadow():
    rows = load(TAB / "shadow_features.csv")
    if rows is None:
        return
    methods = ["input", "divide", "homomorphic", "frequency", "whiten_paper (scan/auto)", "GT"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, dataset in zip(axes, ["shadow_jung", "shadow_rdd"]):
        ax.boxplot([values(rows, "shadow_score", dataset=dataset, method=m) for m in methods], tick_labels=methods,
                   showmeans=True, showfliers=False)
        ax.set(title=f"{dataset}: độ không đều nền (P90−P10)/P90 ↓", ylabel="shadow_score")
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("5.2 Kiểm chứng đặc trưng: trường chiếu sáng sau khử bóng đều hơn bao nhiêu", fontsize=13)
    save(fig, "5_2_do_deu_chieu_sang.png")


def fig_restoration():
    filters = load(TAB / "filters_summary.csv")
    if filters:
        names = ["none", "mean", "gaussian", "median", "bilateral", "nlm", "wiener"]
        datasets = ["gaussian_noise", "salt_pepper", "jpeg"]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        for ax, metric in zip(axes, ["psnr", "ssim", "edge_f1"]):
            for i, dataset in enumerate(datasets):
                ys = [next(r[metric] for r in filters if r["dataset"] == dataset and r["filter"] == n) for n in names]
                ax.bar(np.arange(len(names)) + (i - 1) * .27, ys, .27, label=dataset)
            ax.set_xticks(range(len(names)), names, rotation=15)
            ax.set(title={"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "edge_f1": "F1 biên Canny so với GT ↑"}[metric])
            if metric != "psnr":
                ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
        fig.suptitle("5.3 Khử nhiễu: cùng ảnh nhiễu cho mọi bộ lọc (87 ảnh Jung mỗi tập)", fontsize=13)
        save(fig, "5_3a_bo_loc.png")
    deblur = load(TAB / "deblur_summary.csv")
    if deblur:
        methods = [m for m in dict.fromkeys(r["method"] for r in deblur) if m != "clean (GT)"]
        datasets = ["motion_blur", "defocus_blur", "gaussian_blur"]
        fig, axes = plt.subplots(1, 2, figsize=(17, 5))
        for i, dataset in enumerate(datasets):
            ys = [next(r["psnr"] for r in deblur if r["dataset"] == dataset and r["method"] == m) for m in methods]
            axes[0].bar(np.arange(len(methods)) + (i - 1) * .27, ys, .27, label=dataset)
            ys = [next(r["edge_sharpness"] for r in deblur if r["dataset"] == dataset and r["method"] == m) for m in methods]
            axes[1].bar(np.arange(len(methods)) + (i - 1) * .27, ys, .27, label=dataset)
        clean = np.mean([r["edge_sharpness"] for r in deblur if r["method"] == "clean (GT)"])
        axes[1].axhline(clean, color="k", ls="--", label=f"ảnh sạch (GT) = {clean:.3f}")
        axes[1].axhline(AUTO_THRESHOLDS["edge_sharpness"], color="r", ls=":", label="ngưỡng mờ Auto")
        axes[0].set_ylim(18, 31)
        for ax, title in [(axes[0], "PSNR (dB) ↑"), (axes[1], "Độ sắc biên |∇²I|/|∇I| (đặc trưng ch.2)")]:
            ax.set_xticks(range(len(methods)), methods, rotation=25, ha="right", fontsize=8)
            ax.set(title=title)
            ax.legend(fontsize=8, loc="upper left", ncol=2)
        fig.suptitle("5.3 Khử mờ: chất lượng phục hồi và độ sắc biên sau xử lý", fontsize=13)
        save(fig, "5_3b_khu_mo.png")


def fig_adaptive():
    rows = load(TAB / "diagnosis.csv")
    if rows:
        datasets = list(dict.fromkeys(r["dataset"] for r in rows))
        fig, axes = plt.subplots(1, 2, figsize=(10, 6.5))
        for ax, (key, labels) in zip(axes, [("decided_denoise", ["none", "bilateral", "median"]),
                                            ("decided_blur", ["none", "motion", "defocus", "gaussian"])]):
            matrix = np.array([[np.mean([r[key] == v for r in rows if r["dataset"] == d]) * 100 for v in labels]
                               for d in datasets])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", color="w" if value > 60 else "k", fontsize=8)
            ax.set_xticks(range(len(labels)), labels, rotation=30), ax.set_yticks(range(len(datasets)), datasets)
            ax.set(title=f"{key} (% ảnh trong tập)", xlabel="quyết định của Auto")
        fig.suptitle("5.4 Bộ chẩn đoán Auto trên data/test (ngưỡng dò trên tune OSR)", fontsize=13)
        save(fig, "5_4a_ma_tran_chan_doan.png")
    modes = load(TAB / "modes_summary.csv")
    if modes:
        datasets = list(dict.fromkeys(r["dataset"] for r in modes))
        fig, axes = plt.subplots(1, 2, figsize=(11, 6.5))
        for ax, metric in zip(axes, ["psnr_star", "ssim"]):
            matrix = np.array([[next(r[metric] for r in modes if r["dataset"] == d and r["config"] == m) for m in MODES]
                               for d in datasets])
            delta = matrix - matrix[:, :1]
            ax.imshow(delta, cmap="RdYlGn", vmin=-np.abs(delta).max(), vmax=np.abs(delta).max())
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f"{value:.2f}" if metric == "psnr_star" else f"{value:.3f}", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(MODES)), MODES, rotation=30), ax.set_yticks(range(len(datasets)), datasets)
            ax.set(title=f"{'PSNR* (dB)' if metric == 'psnr_star' else 'SSIM'} · màu = chênh lệch so với input")
        fig.suptitle("5.4 Ba chế độ trên từng loại suy giảm (tắt phối cảnh/chỉnh nghiêng để giữ tọa độ)", fontsize=13)
        save(fig, "5_4b_che_do_theo_tap.png")


def fig_ocr():
    rows = load(TAB / "ocr_docunet.csv")
    if rows is None:
        return
    configs = list(dict.fromkeys(r["config"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, metric in zip(axes, ["cer", "wer"]):
        ax.boxplot([np.clip(values(rows, metric, config=c), 0, 1.5) for c in configs], tick_labels=configs, showmeans=True)
        ax.set(title=f"{metric.upper()} trên 130 ảnh DocUNet (cắt ở 1,5) ↓", ylabel=metric.upper())
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("5.5 OCR Tesseract trước và sau xử lý (văn bản chuẩn = OCR của bản scan phẳng)", fontsize=13)
    save(fig, "5_5_ocr.png")


def fig_ablation_sensitivity():
    ablation = load(TAB / "ablation_summary.csv")
    if ablation:
        items = [r for r in ablation if r["config"] != "input"]
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ["tab:blue" if r["config"].startswith("auto") else "tab:orange" for r in items]
        ax.barh(range(len(items)), [r["psnr_star"] for r in items], color=colors)
        base = next(r["psnr_star"] for r in ablation if r["config"] == "input")
        ax.axvline(base, color="k", ls="--", label=f"input = {base:.2f} dB")
        for i, r in enumerate(items):
            ax.text(r["psnr_star"] + .05, i, f"{r['psnr_star']:.2f} (Δ {r['Δpsnr_star']:+.2f}) · SSIM {r['ssim']:.3f}",
                    va="center", fontsize=8)
        ax.set_yticks(range(len(items)), [r["config"] for r in items], fontsize=9)
        ax.invert_yaxis()
        ax.set(xlabel="PSNR* (dB)", xlim=(min(base, min(r["psnr_star"] for r in items)) - 1,
                                         max(r["psnr_star"] for r in items) + 3))
        ax.legend(loc="lower right")
        fig.suptitle("5.6 Ablation trên tập suy giảm kết hợp (bóng + mờ + nhiễu σ=10, 87 ảnh)\n"
                     "Δ so với cấu hình đầy đủ cùng chế độ; xanh = Auto, cam = Cổ điển", fontsize=12)
        save(fig, "5_6a_ablation.png")
    wiener = load(TAB / "sensitivity_wiener.csv")
    bilateral = load(TAB / "sensitivity_bilateral.csv")
    curves = load(TAB / "sensitivity_thresholds.csv")
    tuning = load("report/tables/osr_shadow_tuning.csv")
    if not (wiener and bilateral and curves and tuning):
        return
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ks, factors = sorted({r["K"] for r in wiener}), sorted({r["length_factor"] for r in wiener})
    for ax, noise in zip(axes[0, :2], [0., 3.]):
        matrix = np.array([[next(r["psnr"] for r in wiener if r["noise_sigma"] == noise and r["K"] == k and r["length_factor"] == f)
                            for f in factors] for k in ks])
        ax.imshow(matrix, cmap="viridis")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_xticks(range(len(factors)), [f"{f:.1f}" for f in factors]), ax.set_yticks(range(len(ks)), ks)
        ax.set(title=f"Wiener PSNR, mờ chuyển động 9 px, nhiễu σ={noise:.0f}", xlabel="độ dài PSF / độ dài thật", ylabel="K")
    sigmas, diameters = sorted({r["sigma_color"] for r in bilateral}), sorted({r["diameter"] for r in bilateral})
    for d in diameters:
        axes[0, 2].plot(sigmas, [next(r["psnr"] for r in bilateral if r["sigma_color"] == s and r["diameter"] == d) for s in sigmas],
                        "o-", label=f"PSNR, d={d:.0f}")
    twin = axes[0, 2].twinx()
    for d in diameters:
        twin.plot(sigmas, [next(r["edge_f1"] for r in bilateral if r["sigma_color"] == s and r["diameter"] == d) for s in sigmas],
                  "s--", alpha=.6, label=f"F1 biên, d={d:.0f}")
    axes[0, 2].set(xscale="log", title="Song phương, nhiễu σ=15: σ_color vs PSNR / F1 biên", xlabel="σ_color", ylabel="PSNR (dB)")
    twin.set_ylabel("F1 biên")
    axes[0, 2].legend(fontsize=7, loc="lower left"), twin.legend(fontsize=7, loc="lower right")
    for ax, metric in zip([axes[1, 0], axes[1, 0], axes[1, 1], axes[1, 1]], AUTO_THRESHOLDS):
        items = [r for r in curves if r["metric"] == metric]
        line, = ax.plot([r["threshold"] for r in items], [r["balanced_accuracy"] for r in items], label=metric)
        ax.axvline(AUTO_THRESHOLDS[metric], color=line.get_color(), ls=":")
        ax.set(xscale="log", ylabel="balanced accuracy (tune)", xlabel="ngưỡng (log)", ylim=(.4, 1.02))
        ax.legend(fontsize=8)
    axes[1, 0].set_title("Độ chính xác theo ngưỡng (vạch chấm = ngưỡng đang dùng)")
    axes[1, 1].set_title("Độ chính xác theo ngưỡng (tiếp)")
    frequency = [dict(r, **ast.literal_eval(r["params"])) for r in tuning if r["method"] == "frequency"]
    frequency = [r for r in frequency if r["levels"] == 1 and r["dilate_size"] == 3]
    ratios, percentiles = sorted({r["kernel_ratio"] for r in frequency}), sorted({r["paper_percentile"] for r in frequency})
    matrix = np.array([[next(r["psnr_raw_mean"] for r in frequency if r["kernel_ratio"] == k and r["paper_percentile"] == p)
                        for p in percentiles] for k in ratios])
    axes[1, 2].imshow(matrix, cmap="viridis")
    for (i, j), value in np.ndenumerate(matrix):
        axes[1, 2].text(j, i, f"{value:.2f}", ha="center", va="center", color="w", fontsize=8)
    axes[1, 2].set_xticks(range(len(percentiles)), percentiles), axes[1, 2].set_yticks(range(len(ratios)), ratios)
    axes[1, 2].set(title="Khử bóng frequency trên OSR (L=1, giãn nở 3): PSNR", xlabel="phân vị màu giấy P",
                   ylabel="kích thước nhân / cạnh ngắn")
    fig.suptitle("5.6 Khảo sát độ nhạy tham số (chỉ trên tập tune OSR, không dùng data/test)", fontsize=13)
    save(fig, "5_6b_do_nhay_tham_so.png")


def fig_timing():
    summary = load(TAB / "timing_docunet_summary.csv")
    scaling = load(TAB / "timing_resolution.csv")
    if not (summary and scaling):
        return
    stages = ["perspective", "deskew", "dewarp", "denoise", "deblur", "shadow", "scan_style", "khác"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    left = np.zeros(len(summary))
    for stage in stages:
        widths = np.array([r[f"t_{stage}"] for r in summary])
        axes[0].barh(range(len(summary)), widths, left=left, label=stage)
        left += widths
    axes[0].set_yticks(range(len(summary)), [r["mode"] for r in summary])
    axes[0].set(title="Thời gian trung bình theo bước (giây/ảnh, 130 ảnh DocUNet)", xlabel="giây")
    axes[0].legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.18))
    for mode in ["classical", "scan", "auto"]:
        items = [r for r in scaling if r["mode"] == mode]
        axes[1].plot([r["megapixels"] for r in items], [r["seconds"] for r in items], "o-", label=mode)
    axes[1].set(title="Thời gian theo kích thước ảnh xử lý (ảnh DocUNet lớn nhất)", xlabel="megapixel", ylabel="giây")
    axes[1].legend()
    fig.suptitle("5.7 Chi phí tính toán (CPU, 1 tiến trình)", fontsize=13)
    save(fig, "5_7a_thoi_gian.png")


def fig_failures():
    ocr = load(TAB / "ocr_docunet.csv")
    if ocr is None:
        return
    auto = {r["image"]: r for r in ocr if r["config"] == "auto"}
    source = {r["image"]: r for r in ocr if r["config"] == "input"}
    worse = sorted(auto, key=lambda k: auto[k]["cer"] - source[k]["cer"], reverse=True)[:3]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for col, name in enumerate(worse):
        axes[0, col].imshow(read_rgb(f"data/test/warp_docunet/input/{name} copy.png"))
        axes[0, col].set_title(f"{name}: ảnh gốc · CER {source[name]['cer']:.2f}", fontsize=9)
        axes[1, col].imshow(read_rgb(f"outputs/report/docunet/auto/{name}.png"))
        axes[1, col].set_title(f"Auto · CER {auto[name]['cer']:.2f}", fontsize=9)
        for ax in axes[:, col]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("5.7 Ca thất bại: 3 ảnh DocUNet mà chế độ Tự động làm CER tăng nhiều nhất (chọn tự động)", fontsize=12)
    save(fig, "5_7b_ca_that_bai.png")

# ------------------------------------------------------------ v1 vs v2 ----
V2_TAB, V2_FIG = Path("report/tables/v2"), Path("report/figures/v2")
# Bảng màu mặc định của skill dataviz, 4 slot đầu theo thứ tự cố định; ảnh vào là xám trung tính. Marker khác nhau
# để không phân biệt chỉ bằng màu.
# Thứ tự vẽ: Auto v2 sau cùng để nằm trên khi trùng điểm với v1.
SERIES = {"input": ("#9c9c9c", "o", "Ảnh vào"), "NLM (OpenCV h=10)": ("#f2a600", "v", "NLM (OpenCV)"),
          "classical v2": ("#00b894", "^", "Classical v2"), "auto v1": ("#f47230", "s", "Auto v1"),
          "auto v2": ("#257de0", "D", "Auto v2")}
CASES = {"combined": "Suy giảm kết hợp (bóng + mờ + nhiễu σ=10)", "gaussian_noise_heavy": "Nhiễu Gaussian σ=30",
         "motion_blur": "Mờ chuyển động 9 px", "defocus_blur_heavy": "Mờ mất nét r=5",
         "salt_pepper": "Nhiễu muối tiêu 2 %", "shadow_jung": "Bóng thật (Jung)"}


def _runs():
    rows = []
    for path in sorted(V2_TAB.glob("runs_*.csv")):
        rows += load(path)
    return rows


def _style(ax):
    ax.grid(axis="x", color="#e6e6e6", lw=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_v2_summary():
    """Dot plot SSIM trên 10 tập test: v1 → v2 của Auto, cùng Classical v2, NLM và ảnh vào."""
    rows = _runs()
    if not rows:
        print("bỏ qua: thiếu report/tables/v2/runs_*.csv")
        return
    from scripts.report_experiments import PAIRED_SETS
    mean = lambda d, c: np.mean([r["ssim"] for r in rows if r["dataset"] == d and r["config"] == c])
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for i, dataset in enumerate(PAIRED_SETS[::-1]):
        ax.annotate("", (mean(dataset, "auto v2"), i), (mean(dataset, "auto v1"), i),
                    arrowprops={"arrowstyle": "->", "color": "#6b6b6b", "lw": 1.2})
        for config, (color, marker, label) in SERIES.items():
            ax.plot(mean(dataset, config), i, marker, color=color, ms=9, mec="white", mew=1.5,
                    label=label if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(PAIRED_SETS)), PAIRED_SETS[::-1])
    ax.set_xlabel("SSIM trung bình (cao hơn là tốt hơn)")
    _style(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Trước và sau cải tiến trên 10 tập test (mũi tên: Auto v1 → v2)", fontsize=12)
    save(fig, "v2_truoc_sau.png", V2_FIG)


def fig_v2_severity():
    """Small multiples: SSIM theo mức nhẹ/vừa/nặng cho từng loại suy giảm."""
    rows = _runs()
    if not rows:
        return
    from scripts.report_experiments import SEVERITY_LEVELS
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    for ax, (name, levels) in zip(axes.flat, SEVERITY_LEVELS.items()):
        for config, (color, marker, label) in SERIES.items():
            ys = [np.mean([r["ssim"] for r in rows if r["dataset"] == d and r["config"] == config]) for d in levels]
            ax.plot(range(3), ys, marker=marker, color=color, lw=2, ms=8, mec="white", mew=1.2, label=label)
        ax.set_xticks(range(3), ["nhẹ", "vừa", "nặng"])
        ax.set_title(name, fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("SSIM")
    axes[1, 0].set_ylabel("SSIM")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("SSIM theo mức độ suy giảm (tập test, mỗi điểm 87 ảnh)", fontsize=12)
    save(fig, "v2_theo_muc_do.png", V2_FIG)


def _zoom_box(target, size=(150, 110)):
    """Ô phóng to: vùng size có mật độ biên Canny của GT lớn nhất (chọn tự động, giống nhau cho mọi cột)."""
    import cv2
    edges = cv2.Canny(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), 50, 150).astype(np.float32)
    density = cv2.boxFilter(edges, -1, size, normalize=True, borderType=cv2.BORDER_CONSTANT)
    h, w = size[1] // 2, size[0] // 2
    density[:h], density[-h:], density[:, :w], density[:, -w:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(density), density.shape)
    return x - w, y - h, size[0], size[1]


def _render_job(job):
    """Chạy lại một chế độ của phiên bản mã đang nạp (v1 nếu worker đổi code_root) cho ảnh được chọn."""
    import importlib
    key, mode, source = job
    from scripts.report_experiments import FIXED
    result = importlib.import_module("src.pipeline").DocRestorer(mode, max_size=None, modules=FIXED).restore(read_rgb(source))
    plan = result["metadata"].get("auto")
    note = ""
    if plan:
        sharpen = plan["sharpen"]
        note = f"khử nhiễu: {plan['denoise'] or 'không'} · mờ: {plan['blur'] or 'không'}" + (
            f" → Wiener {sharpen['psf']}" if sharpen and sharpen["method"] == "wiener" else
            " → unsharp" if sharpen else " → không làm nét")
    return [(key, result["image"], note)]


def fig_v2_cases():
    """Mỗi kịch bản: 3 ảnh tốt nhất / trung vị / tệ nhất theo ΔSSIM của Auto v2 so với ảnh vào (chọn tự động).

    Cột: ảnh vào, phương pháp đối chứng, Classical v2, Auto v1, Auto v2, GT; hàng dưới mỗi ca là vùng phóng to.
    Ghi kèm SSIM / PSNR* (lấy từ runs_*.csv) và quyết định của bộ chẩn đoán; tóm tắt ở truc_quan.md.
    """
    import cv2
    from scripts.report_experiments import BASELINES, WATER_FILLING, TEST, pool_map
    cv2.setNumThreads(1)  # tiến trình cha dùng thread pool của OpenCV rồi fork worker sẽ bị kẹt khóa
    rows = _runs()
    if not rows:
        return
    V2_FIG.mkdir(parents=True, exist_ok=True)
    score = {(r["dataset"], r["image"], r["config"]): r for r in rows}
    notes = ["# So sánh trực quan theo kịch bản (chọn tự động theo ΔSSIM của Auto v2 so với ảnh vào)", "",
             "Mỗi hình: 3 ca tốt nhất / trung vị / tệ nhất. Ghi chú: quyết định của bộ chẩn đoán Auto v1 → v2.", ""]
    for dataset, title in CASES.items():
        images = sorted({r["image"] for r in rows if r["dataset"] == dataset})
        delta = {i: score[(dataset, i, "auto v2")]["ssim"] - score[(dataset, i, "input")]["ssim"] for i in images}
        order = sorted(images, key=delta.get)
        picks = {"tốt nhất": order[-1], "trung vị": order[len(order) // 2], "tệ nhất": order[0]}
        baseline = "Water-Filling (tác giả)" if dataset == "shadow_jung" else "NLM (OpenCV h=10)"
        jobs = [((case, mode), mode, TEST / dataset / "input" / name) for case, name in picks.items()
                for mode in ("classical", "auto")]
        current = {k: (im, note) for row in pool_map(_render_job, jobs) for k, im, note in [row]}
        old = {k: (im, note) for row in pool_map(_render_job, [j for j in jobs if j[1] == "auto"], "outputs/v1_code")
               for k, im, note in [row]}
        columns = ["input", baseline, "classical v2", "auto v1", "auto v2", "GT"]
        fig, axes = plt.subplots(6, 6, figsize=(19, 17), gridspec_kw={"height_ratios": [3, 2] * 3})
        notes += [f"## {title} (`{dataset}`)", "", f"Hình: [v2_ca_{dataset}.png](v2_ca_{dataset}.png)", ""]
        for row, (case, name) in enumerate(picks.items()):
            source, target = TEST / dataset / "input" / name, TEST / dataset / "target" / name
            image, gt = read_rgb(source), read_rgb(target)
            if baseline.startswith("Water"):
                base_image = read_rgb(WATER_FILLING / name)
            else:
                base_image = BASELINES[baseline](image)
            panels = {"input": image, baseline: base_image, "classical v2": current[(case, "classical")][0],
                      "auto v1": old[(case, "auto")][0], "auto v2": current[(case, "auto")][0], "GT": gt}
            if dataset == "shadow_jung":  # ảnh Jung lưu ngược trong bộ dữ liệu, chỉ xoay khi hiển thị
                panels = {k: np.rot90(v, 2) for k, v in panels.items()}
            x, y, w, h = _zoom_box(panels["GT"])
            for col, config in enumerate(columns):
                full, zoom = axes[2 * row, col], axes[2 * row + 1, col]
                full.imshow(panels[config])
                full.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#e24d8b", lw=1.5))
                zoom.imshow(cv2.resize(panels[config][y:y + h, x:x + w], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
                entry = score.get((dataset, name, config))
                metric = f"\nSSIM {entry['ssim']:.3f} · PSNR* {entry['psnr_star']:.2f}" if entry else ""
                full.set_title(("GT (tham chiếu)" if config == "GT" else config) + metric, fontsize=9)
                for ax in (full, zoom):
                    ax.set_xticks([]), ax.set_yticks([])
            axes[2 * row, 0].set_ylabel(f"{case}\n{name}", fontsize=10)
            v1_note, v2_note = old[(case, "auto")][1], current[(case, "auto")][1]
            axes[2 * row + 1, 4].set_xlabel(v2_note, fontsize=8)
            axes[2 * row + 1, 3].set_xlabel(v1_note, fontsize=8)
            notes.append(f"- **{case}** `{name}`: ΔSSIM Auto v2 = {delta[name]:+.3f}; SSIM ảnh vào "
                         f"{score[(dataset, name, 'input')]['ssim']:.3f}, Auto v1 {score[(dataset, name, 'auto v1')]['ssim']:.3f}, "
                         f"Auto v2 {score[(dataset, name, 'auto v2')]['ssim']:.3f}. Chẩn đoán v1: {v1_note}; v2: {v2_note}.")
        notes.append("")
        fig.suptitle(f"{title}: ca tốt nhất / trung vị / tệ nhất theo ΔSSIM của Auto v2 (ô hồng = vùng phóng to ×3)",
                     fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(V2_FIG / f"v2_ca_{dataset}.png", dpi=110)
        plt.close(fig)
        print(V2_FIG / f"v2_ca_{dataset}.png")
    (V2_FIG / "truc_quan.md").write_text("\n".join(notes) + "\n", encoding="utf-8")



def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_geometry()
    fig_shadow()
    fig_restoration()
    fig_adaptive()
    fig_ocr()
    fig_ablation_sensitivity()
    fig_timing()
    fig_failures()
    V2_FIG.mkdir(parents=True, exist_ok=True)
    fig_v2_summary()
    fig_v2_severity()
    fig_v2_cases()


if __name__ == "__main__":
    main()
