"""Dò ngưỡng chẩn đoán của chế độ auto và đo độ chính xác quyết định.

Tập dò: ảnh sạch GT của OSR (data/tune/shadow_osr/target), thêm từng loại suy giảm bằng đúng các hàm
của scripts/make_test_sets.py. Mỗi chỉ số được chọn ngưỡng tối đa hóa balanced accuracy (lấy điểm giữa
khoảng ngưỡng tốt nhất). Sau đó, nếu truyền --test, chấm một lần trên data/test/<loại>/input chưa từng dùng.

    python -m scripts.tune_auto --test data/test
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.make_test_sets import SETS
from src.diagnose import (AUTO_THRESHOLDS, _analysis_gray, cepstrum_analysis, edge_sharpness, impulse_percent,
                          noise_sigma)
from src.utils import image_files, read_rgb

# Chỉ số -> (các loại suy giảm là "dương tính", chiều so sánh: True nếu điểm cao nghĩa là dương tính)
TASKS = {"noise_sigma": ({"gaussian_noise"}, True),
         "impulse_percent": ({"salt_pepper"}, True),
         "edge_sharpness": ({"gaussian_blur", "defocus_blur"}, False),
         "motion_spot": ({"motion_blur"}, True)}
KINDS = ["clean", *SETS]
FUNCTIONS = {"noise_sigma": noise_sigma, "impulse_percent": impulse_percent, "edge_sharpness": edge_sharpness,
             "motion_spot": lambda gray: cepstrum_analysis(gray)["spot"]}


def _scores(image):
    gray = _analysis_gray(image)
    return {name: function(gray) for name, function in FUNCTIONS.items()}


def _tune_job(path):
    clean = read_rgb(path)
    rng = np.random.default_rng(abs(hash(path.name)) % 2**32)
    rows = []
    for kind in KINDS:
        image = clean if kind == "clean" else np.clip(SETS[kind][1](clean.astype(np.float32), rng), 0, 255).astype(np.uint8)
        rows.append({"kind": kind, **_scores(image)})
    return rows


def _test_job(job):
    kind, path = job
    return {"kind": kind, **_scores(read_rgb(path))}


def balanced_accuracy(rows, metric, threshold):
    positives, higher = TASKS[metric]
    hits = {True: [], False: []}
    for row in rows:
        truth = row["kind"] in positives
        predicted = row[metric] > threshold if higher else row[metric] < threshold
        hits[truth].append(predicted == truth)
    return float(np.mean([np.mean(hits[True]), np.mean(hits[False])]))


def best_threshold(rows, metric):
    values = np.unique([row[metric] for row in rows])
    candidates = (values[:-1] + values[1:]) / 2
    accuracy = np.array([balanced_accuracy(rows, metric, t) for t in candidates])
    best = candidates[accuracy >= accuracy.max() - 1e-9]
    return float(np.median(best)), float(accuracy.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", type=Path, default=Path("data/tune/shadow_osr/target"))
    parser.add_argument("--test", type=Path, help="Thư mục data/test để chấm độ chính xác một lần")
    parser.add_argument("--output", type=Path, default=Path("report/tables/auto_thresholds.csv"))
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        rows = [row for result in pool.map(_tune_job, image_files(args.tune)) for row in result]
    test_rows = []
    if args.test:
        jobs = [(kind, p) for kind in KINDS if (args.test / kind / "input").exists()
                for p in image_files(args.test / kind / "input")]
        jobs += [("clean", p) for p in image_files(args.test / "clean")]
        with ProcessPoolExecutor() as pool:
            test_rows = list(pool.map(_test_job, jobs))
    report = []
    for metric in TASKS:
        threshold, accuracy = best_threshold(rows, metric)
        entry = {"metric": metric, "tuned_threshold": round(threshold, 4), "tune_balanced_accuracy": round(accuracy, 4),
                 "used_threshold": AUTO_THRESHOLDS[metric],
                 "tune_accuracy_at_used": round(balanced_accuracy(rows, metric, AUTO_THRESHOLDS[metric]), 4)}
        if test_rows:
            entry["test_accuracy_at_used"] = round(balanced_accuracy(test_rows, metric, AUTO_THRESHOLDS[metric]), 4)
            entry["test_images"] = len(test_rows)
        report.append(entry)
        print(entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[-1]))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
