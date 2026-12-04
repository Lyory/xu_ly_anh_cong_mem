"""Các thực nghiệm bổ sung cho chương 5 của báo cáo. Mỗi lệnh con ghi CSV chi tiết + Markdown tóm tắt
vào report/tables/ch5/. Hình vẽ từ các CSV này: scripts/report_ch5_figures.py.

    python -m scripts.report_experiments modes        # 3 chế độ trên mọi tập test có GT căn pixel
    python -m scripts.report_experiments ablation     # bỏ từng module / đổi thứ tự, tập suy giảm kết hợp
    python -m scripts.report_experiments filters      # 6 bộ lọc trên cùng ảnh nhiễu
    python -m scripts.report_experiments deblur       # các cách khử mờ trên 3 tập mờ
    python -m scripts.report_experiments diagnosis    # ma trận nhầm lẫn của bộ chẩn đoán Auto
    python -m scripts.report_experiments sensitivity  # độ nhạy tham số (chỉ dùng tập tune OSR)
    python -m scripts.report_experiments docunet-run  # chạy 3 chế độ trên DocUNet, đo thời gian từng bước (tuần tự)
    python -m scripts.report_experiments ocr          # CER/WER trên DocUNet (cần docunet-run trước)
    python -m scripts.report_experiments curvature    # độ cong dòng chữ trước/sau nắn (cần docunet-run trước)
    python -m scripts.report_experiments shadow-features  # độ đều chiếu sáng trước/sau khử bóng (Jung, RDD)

Quy ước: các tập có GT tắt phối cảnh và chỉnh nghiêng (như scripts/evaluate.py) để giữ tọa độ pixel.
PSNR* = PSNR sau khi bù độ sáng toàn cục (scripts/tune_shadow.gain_compensate) vì GT Jung có giấy xám còn
chế độ quét/Tự động làm trắng giấy. Không dò tham số trên data/test: lệnh sensitivity chỉ dùng data/tune.
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from scripts.make_test_sets import SETS
from scripts.tune_shadow import gain_compensate
from src.classical.deblur import deblur, disk_psf, gaussian_psf, unsharp_mask
from src.classical.denoise import bilateral_filter, denoise
from src.classical.frequency import motion_psf
from src.diagnose import AUTO_THRESHOLDS, _analysis_gray, auto_plan, edge_sharpness, noise_sigma
from src.metrics import psnr, ssim
from src.pipeline import DEFAULT_ORDER, AUTO_ORDER, DocRestorer, _apply_sharpen
from src.utils import image_files, read_rgb, write_rgb

TEST = Path("data/test")
TUNE = Path("data/tune/shadow_osr/target")
TABLES = Path("report/tables/ch5")
DOCUNET_OUT = Path("outputs/report/docunet")
MAX_SIZE = {"classical": 1800, "scan": 2600, "auto": 2600}
PAIRED_SETS = ["gaussian_noise", "salt_pepper", "jpeg", "gaussian_blur", "motion_blur", "defocus_blur",
               "shadow_synthetic", "combined", "shadow_jung", "shadow_rdd"]
FIXED = {"perspective": False, "deskew": False}


def _init_worker():
    cv2.setNumThreads(1)
    os.environ["OMP_THREAD_LIMIT"] = "1"


def pool_map(function, jobs):
    with ProcessPoolExecutor(initializer=_init_worker) as pool:
        return [row for rows in pool.map(function, jobs, chunksize=2) for row in rows]


def psnr_star(output, target):
    return psnr(gain_compensate(output.astype(np.float64), target).round().astype(np.uint8), target)


def scores(output, target):
    return {"psnr": psnr(output, target), "psnr_star": psnr_star(output, target), "ssim": ssim(output, target)}


def paired_files(name):
    folder = TEST / name
    return [(p, folder / "target" / p.relative_to(folder / "input")) for p in image_files(folder / "input")]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def summarize(rows, keys, metrics):
    """Trung bình theo nhóm keys; trả danh sách dict."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, items in groups.items():
        entry = dict(zip(keys, key), count=len(items))
        for m in metrics:
            values = [float(r[m]) for r in items if r.get(m) not in ("", None)]
            entry[m] = float(np.mean(values)) if values else None
        out.append(entry)
    return out


def write_markdown(path, title, rows, columns, note=""):
    """Bảng Markdown đơn giản; số thực làm tròn 3 chữ số (2 với PSNR)."""
    def fmt(column, value):
        if value is None:
            return "–"
        if isinstance(value, float):
            return f"{value:.2f}" if "psnr" in column or "seconds" in column or column.endswith("_px") else f"{value:.3f}"
        return str(value)
    lines = [f"# {title}", "", note, "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(c, row.get(c)) for c in columns) + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)


# ---------------------------------------------------------------- modes ----
MODE_CONFIGS = {"input": None, "classical": {"mode": "classical"}, "scan": {"mode": "scan"},
                "auto": {"mode": "auto"}}


def _restore_job(job):
    dataset, source, target, configs = job
    image, gt = read_rgb(source), read_rgb(target)
    rows = []
    for name, options in configs.items():
        started = time.perf_counter()
        if options is None:
            output = image
        else:
            options = dict(options)
            modules = {**FIXED, **options.pop("modules", {})}
            output = DocRestorer(max_size=None, modules=modules, **options).restore(image)["image"]
        rows.append({"dataset": dataset, "image": source.name, "config": name,
                     "seconds": time.perf_counter() - started, **scores(output, gt)})
    return rows


def run_modes(_):
    jobs = [(name, s, t, MODE_CONFIGS) for name in PAIRED_SETS for s, t in paired_files(name)]
    rows = pool_map(_restore_job, jobs)
    write_csv(TABLES / "modes.csv", rows)
    summary = summarize(rows, ["dataset", "config"], ["psnr", "psnr_star", "ssim", "seconds"])
    write_csv(TABLES / "modes_summary.csv", summary)
    pivot = []
    for dataset in PAIRED_SETS:
        entry = {"Tập": dataset}
        for row in summary:
            if row["dataset"] == dataset:
                entry["Số ảnh"] = row["count"]
                entry[row["config"]] = f"{row['psnr_star']:.2f} / {row['ssim']:.3f}"
        pivot.append(entry)
    write_markdown(TABLES / "modes.md", "So sánh ba chế độ trên các tập test có GT (PSNR* dB / SSIM)", pivot,
                   ["Tập", "Số ảnh", "input", "classical", "scan", "auto"],
                   "Tắt phối cảnh và chỉnh nghiêng để giữ tọa độ pixel. PSNR* = PSNR sau bù sáng toàn cục.")


# ------------------------------------------------------------- ablation ----
def _swap(order, a, b):
    order = list(order)
    i, j = order.index(a), order.index(b)
    order[i], order[j] = order[j], order[i]
    return order


ABLATION = {
    "input": None,
    "auto (đầy đủ)": {"mode": "auto"},
    "auto − khử nhiễu": {"mode": "auto", "modules": {"denoise": False}},
    "auto − giải chập/làm nét": {"mode": "auto", "modules": {"deblur": False}},
    "auto − làm trắng giấy": {"mode": "auto", "modules": {"shadow": False}},
    "auto, làm trắng giấy trước (thứ tự cổ điển)": {"mode": "auto", "order": list(DEFAULT_ORDER)},
    "auto, giải chập trước khử nhiễu": {"mode": "auto", "order": _swap(AUTO_ORDER, "denoise", "deblur")},
    "classical (đầy đủ)": {"mode": "classical"},
    "classical − khử bóng": {"mode": "classical", "modules": {"shadow": False}},
    "classical − khử nhiễu": {"mode": "classical", "modules": {"denoise": False}},
    "classical − làm nét": {"mode": "classical", "modules": {"deblur": False}},
    "classical − nắn dòng chữ": {"mode": "classical", "modules": {"dewarp": False}},
    "classical, khử bóng frequency": {"mode": "classical", "shadow_method": "frequency"},
    "classical, làm nét trước khử nhiễu": {"mode": "classical", "order": _swap(DEFAULT_ORDER, "denoise", "deblur")},
}


def run_ablation(_):
    kinds = json.loads((TEST / "combined" / "manifest.json").read_text())["blur_kind"]
    jobs = [("combined", s, t, ABLATION) for s, t in paired_files("combined")]
    rows = pool_map(_restore_job, jobs)
    for row in rows:
        row["blur_kind"] = kinds[row["image"]]
    write_csv(TABLES / "ablation.csv", rows)
    summary = summarize(rows, ["config"], ["psnr", "psnr_star", "ssim", "seconds"])
    by_kind = summarize(rows, ["config", "blur_kind"], ["psnr_star"])
    full = {r["config"]: r for r in summary}
    for row in summary:
        base = full["auto (đầy đủ)" if row["config"].startswith("auto") else "classical (đầy đủ)"]
        row["Δpsnr_star"] = row["psnr_star"] - base["psnr_star"] if row["config"] != "input" else None
        row["Δssim"] = row["ssim"] - base["ssim"] if row["config"] != "input" else None
        for item in by_kind:
            if item["config"] == row["config"]:
                row[f"psnr_star_{item['blur_kind']}"] = item["psnr_star"]
    write_csv(TABLES / "ablation_summary.csv", summary)
    write_markdown(TABLES / "ablation.md", "Ablation trên tập suy giảm kết hợp (bóng + mờ + nhiễu σ=10, 87 ảnh)",
                   summary, ["config", "psnr_star", "ssim", "Δpsnr_star", "Δssim", "psnr_star_motion_blur",
                             "psnr_star_defocus_blur", "psnr_star_gaussian_blur", "seconds"],
                   "Δ so với cấu hình đầy đủ cùng chế độ. Ba cột cuối: PSNR* theo loại mờ có trong ảnh.")


# -------------------------------------------------------------- filters ----
FILTERS = ["mean", "gaussian", "median", "bilateral", "nlm", "wiener"]


def edge_f1(output, target, tolerance=1):
    """F1 giữa biên Canny của ảnh ra và của GT, cho phép lệch `tolerance` px: đo mức bảo toàn biên."""
    a = cv2.Canny(cv2.cvtColor(output, cv2.COLOR_RGB2GRAY), 50, 150) > 0
    b = cv2.Canny(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), 50, 150) > 0
    kernel = np.ones((2 * tolerance + 1,) * 2, np.uint8)
    precision = (a & cv2.dilate(b.astype(np.uint8), kernel).astype(bool)).sum() / max(a.sum(), 1)
    recall = (b & cv2.dilate(a.astype(np.uint8), kernel).astype(bool)).sum() / max(b.sum(), 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def _filter_job(job):
    dataset, source, target = job
    image, gt = read_rgb(source), read_rgb(target)
    rows = []
    for name in ["none", *FILTERS]:
        started = time.perf_counter()
        output = image if name == "none" else denoise(image, name)
        seconds = time.perf_counter() - started
        rows.append({"dataset": dataset, "image": source.name, "filter": name, "seconds": seconds,
                     **scores(output, gt), "edge_f1": edge_f1(output, gt),
                     "residual_sigma": noise_sigma(_analysis_gray(output))})
    rows.append({"dataset": dataset, "image": source.name, "filter": "clean (GT)", "seconds": 0, "psnr": None,
                 "psnr_star": None, "ssim": 1., "edge_f1": 1., "residual_sigma": noise_sigma(_analysis_gray(gt))})
    return rows


def run_filters(_):
    jobs = [(name, s, t) for name in ["gaussian_noise", "salt_pepper", "jpeg"] for s, t in paired_files(name)]
    rows = pool_map(_filter_job, jobs)
    write_csv(TABLES / "filters.csv", rows)
    summary = summarize(rows, ["dataset", "filter"], ["psnr", "ssim", "edge_f1", "residual_sigma", "seconds"])
    write_csv(TABLES / "filters_summary.csv", summary)
    for row in summary:
        row["ms"] = row["seconds"] * 1000
    write_markdown(TABLES / "filters.md", "So sánh bộ lọc khử nhiễu trên cùng ảnh nhiễu (87 ảnh Jung mỗi tập)",
                   summary, ["dataset", "filter", "psnr", "ssim", "edge_f1", "residual_sigma", "ms"],
                   "edge_f1: F1 biên Canny so với GT (dung sai 1 px), đo bảo toàn biên. residual_sigma: σ nhiễu "
                   "Immerkær ước lượng trên ảnh ra (GT sạch ≈ giá trị hàng clean). ms: thời gian lọc một ảnh 615×452, đo khi 16 tiến trình chạy song song (chỉ để so sánh tương đối).")


# --------------------------------------------------------------- deblur ----
def _deblur_job(job):
    dataset, source, target = job
    image, gt = read_rgb(source), read_rgb(target)
    plan = auto_plan(image)
    from src.diagnose import cepstrum_analysis
    cep = cepstrum_analysis(_analysis_gray(image))
    motion = motion_psf(max(3, cep["motion_length"]), cep["motion_angle"])
    methods = {
        "input": lambda: image,
        "unsharp a=0.6 (classical)": lambda: unsharp_mask(image, .6),
        "unsharp a=0.28 (scan)": lambda: unsharp_mask(image, .28),
        "Wiener PSF Gaussian σ=1.5": lambda: deblur(image, "wiener", psf=gaussian_psf(9, 1.5), balance=.02),
        "Wiener PSF đĩa r=3": lambda: deblur(image, "wiener", psf=disk_psf(3), balance=.01),
        "Wiener PSF chuyển động (cepstrum)": lambda: deblur(image, "wiener", psf=motion, balance=.01),
        "Richardson–Lucy PSF chuyển động": lambda: deblur(image, "richardson_lucy", psf=motion),
        "Auto (chọn theo chẩn đoán)": lambda: _apply_sharpen(image, plan["sharpen"]),
    }
    rows = []
    for name, method in methods.items():
        started = time.perf_counter()
        output = method()
        rows.append({"dataset": dataset, "image": source.name, "method": name, "seconds": time.perf_counter() - started,
                     **scores(output, gt), "edge_sharpness": edge_sharpness(_analysis_gray(output)),
                     "auto_blur": plan["blur"] or "none"})
    rows.append({"dataset": dataset, "image": source.name, "method": "clean (GT)",
                 "edge_sharpness": edge_sharpness(_analysis_gray(gt))})
    return rows


def run_deblur(_):
    jobs = [(name, s, t) for name in ["motion_blur", "defocus_blur", "gaussian_blur"] for s, t in paired_files(name)]
    rows = pool_map(_deblur_job, jobs)
    write_csv(TABLES / "deblur.csv", rows)
    summary = summarize(rows, ["dataset", "method"], ["psnr", "ssim", "edge_sharpness", "seconds"])
    write_csv(TABLES / "deblur_summary.csv", summary)
    write_markdown(TABLES / "deblur.md", "Khử mờ trên ba tập mờ (87 ảnh Jung mỗi tập)", summary,
                   ["dataset", "method", "psnr", "ssim", "edge_sharpness", "seconds"],
                   "edge_sharpness = |Laplacian|/|gradient| trên 1 % biên mạnh nhất (đặc trưng chẩn đoán mờ); "
                   "càng gần hàng clean (GT) càng tốt. PSNR thô vì các phương pháp không đổi độ sáng giấy.")


# ------------------------------------------------------------ diagnosis ----
def _diagnosis_job(job):
    dataset, path, truth_noise, truth_blur = job
    plan = auto_plan(read_rgb(path))
    return [{"dataset": dataset, "image": path.name, "truth_noise": truth_noise, "truth_blur": truth_blur,
             "decided_denoise": plan["denoise"] or "none", "decided_blur": plan["blur"] or "none", **plan["scores"]}]


def run_diagnosis(_):
    noise = {"gaussian_noise": "gaussian", "salt_pepper": "salt_pepper"}
    blur = {"motion_blur": "motion", "defocus_blur": "defocus", "gaussian_blur": "gaussian"}
    jobs = [("clean", p, "none", "none") for p in image_files(TEST / "clean")]
    for name in [*SETS, "shadow_jung", "shadow_rdd"]:
        jobs += [(name, s, noise.get(name, "none"), blur.get(name, "none")) for s, _ in paired_files(name)]
    kinds = json.loads((TEST / "combined" / "manifest.json").read_text())["blur_kind"]
    jobs += [("combined", s, "gaussian", blur[kinds[s.name]]) for s, _ in paired_files("combined")]
    rows = pool_map(_diagnosis_job, jobs)
    write_csv(TABLES / "diagnosis.csv", rows)
    lines = ["# Ma trận quyết định của bộ chẩn đoán Auto trên data/test", "",
             f"Ngưỡng dùng (dò trên tune OSR): {AUTO_THRESHOLDS}. Hàng = tập (loại suy giảm thật), cột = quyết định.",
             ""]
    for decided, values in [("decided_denoise", ["none", "bilateral", "median"]),
                            ("decided_blur", ["none", "motion", "defocus", "gaussian"])]:
        lines += [f"## {decided}", "", "| Tập | Số ảnh | " + " | ".join(values) + " |", "|" + "---|" * (len(values) + 2)]
        for dataset in dict.fromkeys(r["dataset"] for r in rows):
            items = [r for r in rows if r["dataset"] == dataset]
            lines.append(f"| {dataset} | {len(items)} | " + " | ".join(
                f"{100 * sum(r[decided] == v for r in items) / len(items):.1f} %" for v in values) + " |")
        lines.append("")
    # Độ chính xác tổng: nhiễu (có/không, đúng loại) và mờ (có/không, đúng loại) theo nhãn thật.
    noise_ok = [r["decided_denoise"] == {"none": "none", "gaussian": "bilateral", "salt_pepper": "median"}[r["truth_noise"]]
                for r in rows]
    blur_detect = [(r["decided_blur"] != "none") == (r["truth_blur"] != "none") for r in rows]
    blur_type = [r["decided_blur"] == r["truth_blur"] for r in rows if r["truth_blur"] != "none"]
    lines += [f"- Quyết định khử nhiễu đúng (đúng bộ lọc hoặc đúng là không lọc): {100 * np.mean(noise_ok):.1f} % "
              f"trên {len(rows)} ảnh.",
              f"- Phát hiện có/không mờ đúng: {100 * np.mean(blur_detect):.1f} %; nhận đúng loại mờ trên ảnh mờ: "
              f"{100 * np.mean(blur_type):.1f} % ({len(blur_type)} ảnh)."]
    (TABLES / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(TABLES / "diagnosis.md")


# ---------------------------------------------------------- sensitivity ----
def _sensitivity_job(path):
    """Trên một ảnh sạch OSR: lưới (K, sai số độ dài PSF) cho Wiener và lưới (σ_color, đường kính) cho bilateral."""
    clean = read_rgb(path)
    rng = np.random.default_rng(abs(hash(path.name)) % 2**32)
    rows = []
    angle = rng.uniform(0, 180)
    blurred = cv2.filter2D(clean.astype(np.float32), -1, motion_psf(9, angle), borderType=cv2.BORDER_REFLECT)
    for noise in [0, 3]:
        observed = np.clip(np.rint(blurred + rng.normal(0, noise, clean.shape)), 0, 255).astype(np.uint8)
        for k in [.001, .003, .01, .03, .1]:
            for factor in [.6, .8, 1., 1.2, 1.4]:
                output = deblur(observed, "wiener", psf=motion_psf(9 * factor, angle), balance=k)
                rows.append({"experiment": "wiener", "image": path.name, "noise_sigma": noise, "K": k,
                             "length_factor": factor, "psnr": psnr(output, clean)})
    noisy = np.clip(np.rint(clean + rng.normal(0, 15, clean.shape)), 0, 255).astype(np.uint8)
    for sigma_color in [5, 10, 25, 50, 100]:
        for diameter in [3, 5, 9]:
            output = bilateral_filter(noisy, diameter, sigma_color, diameter / 2 + .5)
            rows.append({"experiment": "bilateral", "image": path.name, "sigma_color": sigma_color,
                         "diameter": diameter, "psnr": psnr(output, clean), "edge_f1": edge_f1(output, clean)})
    return rows


def run_sensitivity(args):
    files = image_files(TUNE)[::max(1, len(image_files(TUNE)) // args.tune_images)][:args.tune_images]
    rows = pool_map(_sensitivity_job, files)
    write_csv(TABLES / "sensitivity.csv", rows)
    wiener = summarize([r for r in rows if r["experiment"] == "wiener"], ["noise_sigma", "K", "length_factor"], ["psnr"])
    bilateral = summarize([r for r in rows if r["experiment"] == "bilateral"], ["sigma_color", "diameter"],
                          ["psnr", "edge_f1"])
    write_csv(TABLES / "sensitivity_wiener.csv", wiener)
    write_csv(TABLES / "sensitivity_bilateral.csv", bilateral)
    # Đường cong độ chính xác theo ngưỡng của 4 đặc trưng chẩn đoán, trên tập tune (như scripts/tune_auto.py).
    from scripts.tune_auto import TASKS, _tune_job, balanced_accuracy
    with ProcessPoolExecutor(initializer=_init_worker) as pool:
        tune_rows = [r for result in pool.map(_tune_job, image_files(TUNE)) for r in result]
    write_csv(TABLES / "diagnosis_features_tune.csv", tune_rows)
    curves = []
    for metric in TASKS:
        values = np.array([r[metric] for r in tune_rows])
        for threshold in np.quantile(values, np.linspace(.01, .99, 99)):
            curves.append({"metric": metric, "threshold": float(threshold),
                           "balanced_accuracy": balanced_accuracy(tune_rows, metric, threshold)})
    write_csv(TABLES / "sensitivity_thresholds.csv", curves)


# ---------------------------------------------------------- docunet-run ----
def docunet_pairs():
    folder = TEST / "warp_docunet"
    return [(p, folder / "target" / f"{p.stem.split('_')[0]}.png") for p in image_files(folder / "input")]


def run_docunet(args):
    """Tuần tự (một tiến trình) để thời gian từng bước không bị ảnh hưởng bởi tiến trình khác."""
    rows = []
    for mode in ["classical", "scan", "auto"]:
        restorer = DocRestorer(mode, max_size=MAX_SIZE[mode])
        for source, _ in docunet_pairs()[:args.limit]:
            image = read_rgb(source)
            result = restorer.restore(image)
            name = source.stem.replace(" copy", "")
            write_rgb(DOCUNET_OUT / mode / f"{name}.png", result["image"])
            meta = result["metadata"]
            geometry = meta.get("paper_geometry") or {}
            rows.append({"mode": mode, "image": name, "height": image.shape[0], "width": image.shape[1],
                         "total_seconds": meta["elapsed_seconds"],
                         **{f"t_{k}": v for k, v in meta["timings"].items()},
                         "paper_found": bool(geometry), "uvdoc_accepted": geometry.get("text_dewarper") == "uvdoc",
                         "warnings": "; ".join(meta["warnings"])})
            print(mode, name, f"{meta['elapsed_seconds']:.2f}s")
    write_csv(TABLES / "timing_docunet.csv", rows)
    stages = ["perspective", "deskew", "dewarp", "denoise", "deblur", "shadow", "scan_style"]
    summary = []
    for mode in ["classical", "scan", "auto"]:
        items = [r for r in rows if r["mode"] == mode]
        entry = {"mode": mode, "count": len(items), "total_seconds": float(np.mean([r["total_seconds"] for r in items])),
                 "median_seconds": float(np.median([r["total_seconds"] for r in items])),
                 "paper_found_%": 100 * np.mean([r["paper_found"] for r in items]),
                 "uvdoc_accepted_%": 100 * np.mean([r["uvdoc_accepted"] for r in items])}
        for stage in stages:
            values = [r.get(f"t_{stage}", 0) or 0 for r in items]
            entry[f"t_{stage}"] = float(np.mean(values))
        # Phần còn lại: đọc/tiền xử lý, chẩn đoán (diagnose, auto_plan).
        entry["t_khác"] = entry["total_seconds"] - sum(entry[f"t_{stage}"] for stage in stages)
        summary.append(entry)
    write_csv(TABLES / "timing_docunet_summary.csv", summary)
    write_markdown(TABLES / "timing.md", "Thời gian xử lý trên 130 ảnh chụp thật DocUNet (giây/ảnh, CPU, 1 tiến trình)",
                   summary, ["mode", "count", "total_seconds", "median_seconds", *[f"t_{s}" for s in stages], "t_khác",
                             "paper_found_%", "uvdoc_accepted_%"],
                   "Ảnh vào cạnh dài ~1500–2000 px; classical giới hạn 1800 px, scan/auto 2600 px (như scan.py). "
                   "t_perspective của scan/auto gồm tách giấy GrabCut + lưới mép + UVDoc (CPU). Lần gọi đầu nạp UVDoc. t_khác = tiền xử lý + diagnose() (chạy ở mọi chế độ, gồm textline_curves) + auto_plan (chỉ auto). paper_found_%: tỉ lệ ảnh nắn theo đường bao giấy (classical chỉ dùng khi không thấy tứ giác Canny).")
    # Thời gian theo độ phân giải: ảnh DocUNet lớn nhất, mỗi mức 3 lần lấy trung vị (không phóng to ảnh).
    image = max((read_rgb(s) for s, _ in docunet_pairs()), key=lambda im: im.shape[0] * im.shape[1])
    scaling = []
    for side in [s for s in [600, 900, 1200, 1500, 1800, 2100, 2400] if s <= max(image.shape[:2])]:
        for mode in ["classical", "scan", "auto"]:
            restorer = DocRestorer(mode, max_size=side)
            times = [restorer.restore(image)["metadata"]["elapsed_seconds"] for _ in range(3)]
            scaling.append({"mode": mode, "max_side": side, "megapixels": side * side * min(image.shape[:2]) /
                            max(image.shape[:2]) / 1e6, "seconds": float(np.median(times))})
    write_csv(TABLES / "timing_resolution.csv", scaling)


# ------------------------------------------------------------------ ocr ----
OCR_SOURCES = {"input": None, "classical": DOCUNET_OUT / "classical", "scan": DOCUNET_OUT / "scan",
               "auto": DOCUNET_OUT / "auto", "uvdoc (chỉ UVDoc)": Path("outputs/docunet/uvdoc")}


def _ocr_text(image):
    from src.ocr import recognize
    return " ".join(recognize(image, "eng", psm=3).split())


def _ocr_job(job):
    source, target = job
    from src.metrics import text_metrics
    name = source.stem.replace(" copy", "")
    reference = _ocr_text(read_rgb(target))
    rows = []
    for config, folder in OCR_SOURCES.items():
        path = source if folder is None else folder / f"{name}.png"
        if not path.exists():
            continue
        text = _ocr_text(read_rgb(path))
        rows.append({"image": name, "config": config, "reference_words": len(reference.split()),
                     "output_words": len(text.split()), **text_metrics(text, reference)})
    return rows


def run_ocr(args):
    rows = pool_map(_ocr_job, docunet_pairs())
    write_csv(TABLES / "ocr_docunet.csv", rows)
    summary = []
    for subset, keep in [("tất cả", lambda r: True), (f"nhiều chữ (≥ {args.min_words} từ)",
                                                         lambda r: r["reference_words"] >= args.min_words)]:
        for config in OCR_SOURCES:
            items = [r for r in rows if r["config"] == config and keep(r)]
            if items:
                summary.append({"subset": subset, "config": config, "count": len(items),
                                "cer_mean": float(np.mean([r["cer"] for r in items])),
                                "cer_median": float(np.median([r["cer"] for r in items])),
                                "wer_mean": float(np.mean([r["wer"] for r in items])),
                                "wer_median": float(np.median([r["wer"] for r in items]))})
    write_csv(TABLES / "ocr_docunet_summary.csv", summary)
    write_markdown(TABLES / "ocr.md", "OCR Tesseract trên DocUNet: CER/WER trước và sau xử lý", summary,
                   ["subset", "config", "count", "cer_mean", "cer_median", "wer_mean", "wer_median"],
                   "Văn bản chuẩn = OCR Tesseract (eng, psm 3) của bản scan phẳng cùng tài liệu, theo giao thức "
                   "DewarpNet/DocTr; vì vậy CER đo mức đọc được so với scan, không phải so với văn bản gõ tay. "
                   "Chuẩn hóa: gộp khoảng trắng. CER có thể > 1 khi OCR sinh nhiều ký tự rác.")


# ------------------------------------------------------------ curvature ----
def _curvature_job(job):
    from src.classical.dewarp_classic import text_line_curvature
    source, target = job
    name = source.stem.replace(" copy", "")
    rows = []
    paths = {"scan phẳng (GT)": target, **{k: (source if v is None else v / f"{name}.png") for k, v in OCR_SOURCES.items()}}
    for config, path in paths.items():
        if path.exists():
            rows.append({"image": name, "config": config, **text_line_curvature(read_rgb(path))})
    return rows


def run_curvature(_):
    rows = pool_map(_curvature_job, docunet_pairs())
    write_csv(TABLES / "curvature_docunet.csv", rows)
    summary = summarize(rows, ["config"], ["curvature_px", "ink_fraction"])
    for row in summary:
        row["curvature_median_px"] = float(np.median([r["curvature_px"] for r in rows if r["config"] == row["config"]]))
    write_csv(TABLES / "curvature_docunet_summary.csv", summary)
    write_markdown(TABLES / "curvature.md", "Độ cong dòng chữ trước/sau nắn trên DocUNet (130 ảnh)", summary,
                   ["config", "count", "curvature_px", "curvature_median_px", "ink_fraction"],
                   "curvature_px: độ lệch trung vị của dòng chữ so với đường thẳng (px, ảnh chuẩn hóa rộng 1000 px), "
                   "đo bằng tương quan chéo profile giữa các dải dọc (src.classical.dewarp_classic.text_line_curvature).")


# ------------------------------------------------------ shadow-features ----
def illumination_features(image):
    """Độ không đều chiếu sáng của nền giấy: (P90 − P10)/P90 của nền ước lượng (như src.diagnose.diagnose)
    và hệ số biến thiên std/mean của nền. Chiếu sáng đều ⇒ cả hai nhỏ."""
    from src.classical.shadow_removal import estimate_background
    background = cv2.cvtColor(estimate_background(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
    p10, p90 = np.percentile(background, [10, 90])
    return {"shadow_score": float((p90 - p10) / max(p90, 1)), "background_cv": float(background.std() / max(background.mean(), 1))}


def _shadow_features_job(job):
    from src.classical.scan import whiten_paper
    from src.classical.shadow_removal import remove_shadow
    dataset, source, target = job
    image, gt = read_rgb(source), read_rgb(target)
    methods = {"input": lambda: image, "divide": lambda: remove_shadow(image, "divide"),
               "homomorphic": lambda: remove_shadow(image, "homomorphic", cutoff=.005, percentile=99),
               "frequency": lambda: remove_shadow(image, "frequency"), "whiten_paper (scan/auto)": lambda: whiten_paper(image),
               "GT": lambda: gt}
    return [{"dataset": dataset, "image": source.name, "method": name, **illumination_features(method())}
            for name, method in methods.items()]


def run_shadow_features(_):
    jobs = [(name, s, t) for name in ["shadow_jung", "shadow_rdd"] for s, t in paired_files(name)]
    rows = pool_map(_shadow_features_job, jobs)
    write_csv(TABLES / "shadow_features.csv", rows)
    summary = summarize(rows, ["dataset", "method"], ["shadow_score", "background_cv"])
    write_csv(TABLES / "shadow_features_summary.csv", summary)
    write_markdown(TABLES / "shadow_features.md", "Độ đều chiếu sáng của nền giấy trước/sau khử bóng", summary,
                   ["dataset", "method", "count", "shadow_score", "background_cv"],
                   "shadow_score = (P90 − P10)/P90 của nền ước lượng (giãn nở + trung vị); background_cv = std/mean "
                   "của nền. Giá trị nhỏ ⇒ chiếu sáng đều. Homomorphic dùng tham số dò trên OSR (cutoff 0,005, P99, như configs/shadow_benchmark.yaml).")


COMMANDS = {"shadow-features": run_shadow_features, "modes": run_modes, "ablation": run_ablation, "filters": run_filters, "deblur": run_deblur,
            "diagnosis": run_diagnosis, "sensitivity": run_sensitivity, "docunet-run": run_docunet, "ocr": run_ocr,
            "curvature": run_curvature}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*COMMANDS, "all"])
    parser.add_argument("--limit", type=int, help="docunet-run: chỉ chạy N ảnh đầu (thử nhanh)")
    parser.add_argument("--min-words", type=int, default=150, help="ocr: ngưỡng từ của tập con nhiều chữ")
    parser.add_argument("--tune-images", type=int, default=60, help="sensitivity: số ảnh OSR dùng")
    args = parser.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    for name in (COMMANDS if args.command == "all" else [args.command]):
        started = time.perf_counter()
        COMMANDS[name](args)
        print(f"[{name}] {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
