"""Dò tham số khử bóng cổ điển trên một tập có GT (mặc định OSR), không dùng tập test.

PSNR tính như SCRIPT_PSNR.m của Jung: RGB uint8 nguyên kích thước, đỉnh 255.
Với divide/homomorphic, chọn tham số theo PSNR sau khi bù độ sáng toàn cục (mỗi kênh nhân một hệ số để
trung bình khớp GT): GT của OSR có nền giấy xám (~185) còn output làm trắng nền
(~250), nên PSNR thô chủ yếu đo độ phơi sáng của bộ dữ liệu chứ không đo bóng.
Riêng frequency giữ màu giấy của vùng sáng trong ảnh vào, nên chọn theo PSNR thô.
"""
import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from src.utils import image_files, read_rgb
from src.classical.shadow_removal import remove_shadow

GRID = {
    "divide": {"kernel_ratio": [.02, .035, .05, .08, .12, .18], "dilate_size": [3, 5, 9, 15, 21]},
    "homomorphic": {"cutoff": [.005, .01, .015, .025, .04, .06, .1], "percentile": [80, 90, 95, 99]},
    "frequency": {"levels": [0, 1, 2], "kernel_ratio": [.035, .05, .08], "dilate_size": [3, 5],
                  "paper_percentile": [80, 85, 90, 95, 99]},
}
# frequency giữ màu giấy thật nên chọn theo PSNR thô; divide/homomorphic ép nền trắng nên chọn theo PSNR bù sáng.
SELECT_RAW = {"frequency"}


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def gain_compensate(output, target):
    """Nhân mỗi kênh để trung bình bằng GT; bỏ chênh lệch phơi sáng toàn cục."""
    scale = target.reshape(-1, 3).mean(0) / np.maximum(output.reshape(-1, 3).mean(0), 1)
    return np.clip(output * scale, 0, 255)


def score(job):
    method, params, pairs = job
    raw, compensated = [], []
    for i, t in pairs:
        output, target = remove_shadow(read_rgb(i), method, **params).astype(np.float64), read_rgb(t)
        raw.append(psnr(output, target))
        compensated.append(psnr(gain_compensate(output, target), target))
    return method, params, float(np.mean(compensated)), float(np.mean(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/tune/shadow_osr/input"))
    parser.add_argument("--target", type=Path, default=Path("data/tune/shadow_osr/target"))
    parser.add_argument("--output", type=Path, default=Path("report/tables/osr_shadow_tuning.csv"))
    args = parser.parse_args()
    pairs = [(p, args.target / p.relative_to(args.input)) for p in image_files(args.input)]
    if not pairs:
        parser.error(f"No images in {args.input}")
    jobs = [(method, dict(zip(grid, values)), pairs)
            for method, grid in GRID.items() for values in itertools.product(*grid.values())]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(score, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "params", "psnr_gain_comp_mean", "psnr_raw_mean", "count"])
        for method, params, compensated, raw in results:
            writer.writerow([method, params, f"{compensated:.4f}", f"{raw:.4f}", len(pairs)])
    for method in GRID:
        best = max((r for r in results if r[0] == method), key=lambda r: r[3 if method in SELECT_RAW else 2])
        print(f"{method}: best {best[1]} psnr_gain_comp={best[2]:.2f} psnr_raw={best[3]:.2f}")


if __name__ == "__main__":
    main()
