"""Dò ngưỡng chẩn đoán của chế độ auto và đo độ chính xác quyết định.

Tập dò: data/tune/osr_synth (GT OSR + suy giảm sinh bằng scripts/make_test_sets.py, đủ ba mức nhẹ/vừa/nặng và
tập kết hợp), thêm 237 ảnh bóng thật của OSR làm mẫu âm cho đặc trưng mờ chuyển động. Mỗi ngưỡng được dò trên
đúng nhóm ảnh mà nó áp dụng (ví dụ ngưỡng *_noisy chỉ trên ảnh có nhiễu Gaussian), chọn ngưỡng tối đa hóa
balanced accuracy (điểm giữa khoảng ngưỡng tốt nhất). Nếu truyền --test, chấm một lần trên data/test.

    python -m scripts.tune_auto --test data/test
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from src.diagnose import (AUTO_THRESHOLDS, DEFOCUS_MIN_CEPSTRUM, _analysis_gray, cepstrum_analysis, denoised_for_analysis, edge_sharpness,
                          impulse_percent, noise_sigma)
from src.utils import image_files, read_rgb

TUNE = Path("data/tune/osr_synth")
REAL_SHADOW = Path("data/tune/shadow_osr/input")
NOISE_SETS = ("gaussian_noise", "combined")
BLUR_SETS = ("gaussian_blur", "defocus_blur")


def _base(name):
    """Tên loại suy giảm, bỏ hậu tố mức độ."""
    return name.removesuffix("_light").removesuffix("_heavy")


def _noisy(row):
    return _base(row["set"]) in NOISE_SETS


def _impulse(row):
    return _base(row["set"]) == "salt_pepper"


# Ngưỡng -> (đặc trưng, nhóm ảnh xét, nhãn dương, True nếu điểm cao là dương)
TASKS = {
    "impulse_percent": ("impulse_percent", lambda r: True, _impulse, True),
    "noise_sigma": ("noise_sigma", lambda r: not _impulse(r), _noisy, True),
    "motion_spot": ("motion_spot", lambda r: not _noisy(r) and not _impulse(r),
                    lambda r: r["blur"] == "motion_blur", True),
    "edge_sharpness": ("edge_sharpness", lambda r: not _noisy(r) and not _impulse(r) and r["blur"] != "motion_blur",
                       lambda r: r["blur"] in BLUR_SETS, False),
    "motion_spot_noisy": ("motion_spot", _noisy, lambda r: r["blur"] == "motion_blur", True),
    "edge_sharpness_noisy": ("edge_sharpness_denoised", lambda r: _noisy(r) and r["blur"] != "motion_blur",
                             lambda r: r["blur"] in BLUR_SETS, False),
    # Phân biệt mất nét / Gaussian trên ảnh mờ không nhiễu có đáy cepstrum ≥ DEFOCUS_MIN_CEPSTRUM.
    "ring_depth": ("ring_depth", lambda r: not _noisy(r) and r["blur"] in BLUR_SETS and
                   r["cepstrum_minimum"] >= DEFOCUS_MIN_CEPSTRUM, lambda r: r["blur"] == "defocus_blur", True),
}


def features(job):
    """Mọi đặc trưng chẩn đoán của một ảnh; độ sắc biên đo cả trên ảnh gốc lẫn ảnh đã khử nhiễu NLM."""
    name, path, blur = job
    cv2.setNumThreads(1)
    gray = _analysis_gray(read_rgb(path))
    sigma = noise_sigma(gray)
    cepstrum = cepstrum_analysis(gray)
    return {"set": name, "image": path.name, "blur": blur, "noise_sigma": sigma, "impulse_percent": impulse_percent(gray),
            "edge_sharpness": edge_sharpness(gray),
            "edge_sharpness_denoised": edge_sharpness(denoised_for_analysis(gray, sigma)),
            "motion_spot": cepstrum["spot"], "cepstrum_minimum": cepstrum["ring_minimum"],
            "ring_depth": cepstrum["ring_depth"]}


def jobs_for(root):
    """(tập, ảnh, loại mờ thật) cho mọi tập suy giảm tổng hợp trong root (có manifest.json, bỏ warp) và ảnh sạch."""
    jobs = [("clean", p, "none") for p in image_files(root / "clean")]
    for folder in sorted(d for d in root.iterdir() if (d / "manifest.json").exists() and d.name != "warp"):
        kinds = json.loads((folder / "manifest.json").read_text()).get("blur_kind", {})
        for path in image_files(folder / "input"):
            base = _base(folder.name)
            jobs.append((folder.name, path, kinds.get(path.name, base if "blur" in base else "none")))
    return jobs


def balanced_accuracy(rows, task, threshold):
    metric, population, positive, higher = TASKS[task]
    hits = {True: [], False: []}
    for row in filter(population, rows):
        truth = positive(row)
        predicted = row[metric] > threshold if higher else row[metric] < threshold
        hits[truth].append(predicted == truth)
    return float(np.mean([np.mean(hits[True]), np.mean(hits[False])]))


def best_threshold(rows, task):
    metric, population = TASKS[task][:2]
    values = np.unique([row[metric] for row in filter(population, rows)])
    candidates = (values[:-1] + values[1:]) / 2
    accuracy = np.array([balanced_accuracy(rows, task, t) for t in candidates])
    best = candidates[accuracy >= accuracy.max() - 1e-9]
    return float(np.median(best)), float(accuracy.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", type=Path, default=TUNE)
    parser.add_argument("--test", type=Path, help="Thư mục data/test để chấm độ chính xác một lần")
    parser.add_argument("--output", type=Path, default=Path("report/tables/auto_thresholds.csv"))
    parser.add_argument("--features", type=Path, default=Path("report/tables/ch5/diagnosis_features_tune.csv"))
    args = parser.parse_args()
    jobs = jobs_for(args.tune) + [("shadow_osr_real", p, "none") for p in image_files(REAL_SHADOW)]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(features, jobs, chunksize=8))
    args.features.parent.mkdir(parents=True, exist_ok=True)
    with args.features.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    test_rows = []
    if args.test:
        test_jobs = [j for j in jobs_for(args.test) if j[0] not in ("shadow_jung", "shadow_rdd")]
        with ProcessPoolExecutor() as pool:
            test_rows = list(pool.map(features, test_jobs, chunksize=8))
    report = []
    for task in TASKS:
        threshold, accuracy = best_threshold(rows, task)
        entry = {"metric": task, "tuned_threshold": round(threshold, 4), "tune_balanced_accuracy": round(accuracy, 4),
                 "used_threshold": AUTO_THRESHOLDS[task],
                 "tune_accuracy_at_used": round(balanced_accuracy(rows, task, AUTO_THRESHOLDS[task]), 4)}
        if test_rows:
            entry["test_accuracy_at_used"] = round(balanced_accuracy(test_rows, task, AUTO_THRESHOLDS[task]), 4)
            entry["test_images"] = len(test_rows)
        report.append(entry)
        print(entry)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[-1]))
        writer.writeheader()
        writer.writerows(report)
    real = [r["motion_spot"] for r in rows if r["set"] == "shadow_osr_real"]
    print(f"motion_spot trên ảnh bóng thật OSR: max {max(real):.2f}, P99 {np.percentile(real, 99):.2f}")


if __name__ == "__main__":
    main()
