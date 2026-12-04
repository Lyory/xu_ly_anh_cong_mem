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


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)
    print(FIG / name)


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


if __name__ == "__main__":
    main()
