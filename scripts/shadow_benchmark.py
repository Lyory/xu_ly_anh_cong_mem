"""Benchmark khử bóng theo cách trình bày của FSENet / SD7K (Li và cs., ICCV 2023).

- Chỉ số giống infer.py của SD7K: RMSE (thang 0–255), PSNR, SSIM trên ảnh RGB nguyên kích thước,
  lấy trung bình từng ảnh. SSIM dùng src/metrics.py (cửa sổ Gaussian σ = 1,5).
- Bảng gộp: mỗi hàng là một phương pháp, mỗi nhóm cột là một tập dữ liệu (RMSE↓ PSNR↑ SSIM↑).
- Hình so sánh: mỗi hàng một ảnh, các cột là Input | các phương pháp | Target, kèm khung phóng to.
  Ảnh mẫu lấy ở các phân vị PSNR của phương pháp `ours` (không chọn tay).
- Tập `role: tune` là nơi dò tham số. Tập `role: test` chưa từng dùng khi dò (cross-dataset).
  Tập chưa có trên máy được bỏ qua và ghi chú trong bảng.
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import yaml
from src.metrics import psnr, rmse, ssim
from src.pipeline import DocRestorer
from src.utils import image_files, read_rgb, write_rgb

_RESTORERS = {}


def _precomputed(folder, relative):
    """Output có sẵn của tác giả khác; tên file có thể thêm hậu tố (vd rect_1.jpg_out.bmp)."""
    matches = sorted(Path(folder).glob(f"{relative.name}*")) or sorted(Path(folder).glob(f"{relative.stem}.*"))
    if not matches:
        raise FileNotFoundError(f"No output for {relative} in {folder}")
    return read_rgb(matches[0])


def run_method(method, dataset, image, relative):
    """Trả (ảnh output, giây xử lý) hoặc None nếu phương pháp không có trên tập này."""
    if "outputs" in method:
        folder = method["outputs"].get(dataset)
        return None if folder is None else (_precomputed(folder, relative), 0.)
    if "options" not in method:
        return image, 0.
    if method["name"] not in _RESTORERS:
        options = dict(method["options"])
        modules = {"perspective": False, "deskew": False, "dewarp": False, "denoise": False, "deblur": False}
        modules.update(options.pop("modules", {}))
        _RESTORERS[method["name"]] = DocRestorer(max_size=None, modules=modules, **options)
    started = time.perf_counter()
    output = _RESTORERS[method["name"]].restore(image)["image"]
    return output, time.perf_counter() - started


def _score(job):
    dataset, input_path, target_path, relative, methods = job
    image, target = read_rgb(input_path), read_rgb(target_path)
    rows = []
    for method in methods:
        result = run_method(method, dataset["name"], image, relative)
        if result is not None:
            output, seconds = result
            rows.append({"dataset": dataset["name"], "image": str(relative), "method": method["name"],
                         "rmse": rmse(output, target), "psnr": psnr(output, target),
                         "ssim": ssim(output, target), "seconds": seconds})
    return rows


def pairs(dataset):
    root_in, root_t = Path(dataset["input"]), Path(dataset["target"])
    return [(p, root_t / p.relative_to(root_in), p.relative_to(root_in)) for p in image_files(root_in)]


def markdown_table(rows, datasets, methods, missing):
    """Bảng kiểu FSENet: hàng = phương pháp, nhóm cột = tập dữ liệu; in đậm giá trị tốt nhất."""
    present = [d for d in datasets if d["name"] not in missing]
    means = {}
    for d in present:
        for m in methods:
            selected = [r for r in rows if r["dataset"] == d["name"] and r["method"] == m["name"]]
            if selected:
                means[d["name"], m["name"]] = {k: float(np.mean([r[k] for r in selected]))
                                               for k in ("rmse", "psnr", "ssim", "seconds")} | {"n": len(selected)}
    best = {}
    for d in present:
        values = [v for (dn, mn), v in means.items() if dn == d["name"] and mn != "Input"]
        if values:
            best[d["name"]] = {"rmse": min(v["rmse"] for v in values), "psnr": max(v["psnr"] for v in values),
                               "ssim": max(v["ssim"] for v in values)}
    header = "| Phương pháp | " + " | ".join(
        f"{d['name']} ({'tune' if d['role'] == 'tune' else 'test'}, {len(pairs(d))}) RMSE↓ | PSNR↑ | SSIM↑"
        for d in present) + " |"
    lines = [header, "|---|" + "---:|" * (3 * len(present))]
    for m in methods:
        cells = []
        for d in present:
            v = means.get((d["name"], m["name"]))
            if v is None:
                cells += ["–"] * 3
                continue
            for key, fmt in (("rmse", "{:.2f}"), ("psnr", "{:.2f}"), ("ssim", "{:.3f}")):
                text = fmt.format(v[key])
                is_best = m["name"] != "Input" and fmt.format(best[d["name"]][key]) == text
                cells.append(f"**{text}**" if is_best else text)
        label = f"**{m['name']}**" if m.get("ours") else m["name"]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    timing = ["", "Thời gian trung bình của cả DocRestorer.restore (giây/ảnh, CPU, chạy song song nhiều tiến trình; "
              "phần lớn là chi phí chung của pipeline, không riêng bước khử bóng):", "",
              "| Phương pháp | " + " | ".join(d["name"] for d in present) + " |",
              "|---|" + "---:|" * len(present)]
    for m in methods:
        if "options" in m:
            timing.append(f"| {m['name']} | " + " | ".join(
                f"{means[d['name'], m['name']]['seconds']:.3f}" if (d["name"], m["name"]) in means else "–"
                for d in present) + " |")
    notes = [""] + [f"- Tập **{name}** chưa có trên máy, bỏ qua (xem `data/test/README.md`)." for name in missing]
    return "\n".join(lines + timing + notes) + "\n"


def _zoom_box(image, target, size):
    """Ô vuông có chênh lệch input–GT trung bình lớn nhất, tức vùng bóng đậm nhất."""
    diff = np.abs(image.astype(np.float32) - target.astype(np.float32)).mean(2)
    score = cv2.boxFilter(diff, -1, (size, size), normalize=True)
    h, w = diff.shape
    half = size // 2
    score[:half], score[h - half:], score[:, :half], score[:, w - half:] = -1, -1, -1, -1
    y, x = np.unravel_index(np.argmax(score), score.shape)
    return x - half, y - half


def comparison_figure(rows, dataset, methods, ours, samples, path, tile=260):
    """Lưới Input | phương pháp… | Target, mỗi ô kèm khung phóng to vùng bóng."""
    scored = sorted((r["psnr"], r["image"]) for r in rows if r["dataset"] == dataset["name"] and r["method"] == ours)
    if not scored:
        return
    picks = [scored[int(q * (len(scored) - 1))][1] for q in np.linspace(.25, .75, samples)]
    columns = [m for m in methods if any(r["dataset"] == dataset["name"] and r["method"] == m["name"] for r in rows)]
    header_h, font = 28, cv2.FONT_HERSHEY_SIMPLEX
    names = [m["name"] for m in columns] + ["Target"]
    grid = []
    for name in dict.fromkeys(picks):
        relative = Path(name)
        image = read_rgb(Path(dataset["input"]) / relative)
        target = read_rgb(Path(dataset["target"]) / relative)
        outputs = [run_method(m, dataset["name"], image, relative)[0] for m in columns] + [target]
        size = max(16, min(image.shape[:2]) // 4)
        x, y = _zoom_box(image, target, size)
        cells = []
        for output in outputs:
            scale = tile / max(output.shape[:2])
            full = cv2.resize(output, (round(output.shape[1] * scale), round(output.shape[0] * scale)),
                              interpolation=cv2.INTER_AREA)
            box = (round(x * scale), round(y * scale), round((x + size) * scale), round((y + size) * scale))
            full = cv2.rectangle(full.copy(), box[:2], box[2:], (220, 30, 30), 2)
            canvas = np.full((tile, tile, 3), 255, np.uint8)
            canvas[:full.shape[0], :full.shape[1]] = full
            crop = cv2.resize(output[y:y + size, x:x + size], (tile, tile), interpolation=cv2.INTER_CUBIC)
            cells.append(np.vstack([canvas, crop]))
        grid.append(np.hstack([np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=255) for c in cells]))
    header = np.full((header_h, grid[0].shape[1], 3), 255, np.uint8)
    for i, name in enumerate(names):
        cv2.putText(header, name[:28], (i * (tile + 8) + 8, 20), font, .5, (0, 0, 0), 1, cv2.LINE_AA)
    write_rgb(path, np.vstack([header] + grid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/shadow_benchmark.yaml"))
    parser.add_argument("--output", type=Path, default=Path("report/tables/shadow_benchmark.csv"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    datasets, methods = config["datasets"], config["methods"]
    ours = next(m["name"] for m in methods if m.get("ours"))
    missing = [d["name"] for d in datasets if not Path(d["input"]).exists() or not image_files(d["input"])]
    jobs = [(d, i, t, r, methods) for d in datasets if d["name"] not in missing for i, t, r in pairs(d)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(_score, jobs, chunksize=4) for row in result]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = markdown_table(rows, datasets, methods, missing)
    args.output.with_suffix(".md").write_text(table, encoding="utf-8")
    for d in datasets:
        if d["name"] not in missing:
            comparison_figure(rows, d, methods, ours, args.samples,
                              args.figures / f"shadow_benchmark_{d['name'].lower()}.jpg")
    print(table)


if __name__ == "__main__":
    main()
