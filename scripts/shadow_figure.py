"""Hình so sánh một ảnh test theo kiểu Fig. 6 của FSENet.

Các cột: Input | thuật toán đã công bố (output gốc của tác giả) | kết quả của project | Target.
Dưới mỗi ảnh có hai khung phóng to. Khung đỏ là vùng bóng đậm nhất (chênh lệch input–GT lớn nhất).
Khung xanh là vùng nhiều chi tiết chữ nhất trong GT, không chồng lên khung đỏ.
Nhãn và PSNR/SSIM ghi dưới mỗi cột. Phương pháp lấy từ configs/shadow_benchmark.yaml.

    python -m scripts.shadow_figure --dataset Jung --image rect_71.jpg \\
      --methods Input "Kligler (CVPR'18)" "Water-Filling (ACCV'18)" "frequency (ours, OSR-tuned)"
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from scripts.shadow_benchmark import run_method
from src.metrics import psnr, ssim
from src.utils import read_rgb

RED, GREEN = (230, 30, 30), (40, 200, 40)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def _window_score(values, size):
    score = cv2.boxFilter(values.astype(np.float32), -1, (size, size))
    half = size // 2
    score[:half], score[-half:], score[:, :half], score[:, -half:] = -1, -1, -1, -1
    return score


def zoom_boxes(image, target, size):
    """Trả (x, y) góc trên trái của khung đỏ (bóng) và khung xanh (chi tiết chữ)."""
    shadow = _window_score(np.abs(image.astype(np.float32) - target.astype(np.float32)).mean(2), size)
    y, x = np.unravel_index(np.argmax(shadow), shadow.shape)
    detail = _window_score(np.abs(cv2.Laplacian(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), cv2.CV_32F)), size)
    detail[max(0, y - size):y + size, max(0, x - size):x + size] = -1  # không chồng khung đỏ
    y2, x2 = np.unravel_index(np.argmax(detail), detail.shape)
    half = size // 2
    return (x - half, y - half), (x2 - half, y2 - half)


def column(output, boxes, size, width, label, score, font, small):
    """Ảnh toàn trang có hai khung màu, bên dưới là hai vùng phóng to, nhãn và điểm."""
    scale = width / output.shape[1]
    full = Image.fromarray(cv2.resize(output, (width, round(output.shape[0] * scale)), interpolation=cv2.INTER_AREA))
    draw = ImageDraw.Draw(full)
    side = width // 2 - 3
    crops = []
    for (x, y), color in zip(boxes, (RED, GREEN)):
        draw.rectangle([x * scale, y * scale, (x + size) * scale, (y + size) * scale], outline=color, width=3)
        crop = Image.fromarray(output[y:y + size, x:x + size]).resize((side, side), Image.BICUBIC)
        ImageDraw.Draw(crop).rectangle([0, 0, side - 1, side - 1], outline=color, width=3)
        crops.append(crop)
    cell = Image.new("RGB", (width, full.height + 6 + side + 64), "white")
    cell.paste(full, (0, 0))
    cell.paste(crops[0], (0, full.height + 6))
    cell.paste(crops[1], (width - side, full.height + 6))
    draw = ImageDraw.Draw(cell)
    top = full.height + 6 + side + 8
    draw.text((width / 2, top), label, fill="black", font=font, anchor="ma")
    draw.text((width / 2, top + 28), score, fill=(70, 70, 70), font=small, anchor="ma")
    return cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/shadow_benchmark.yaml"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--methods", nargs="+", help="Tên phương pháp trong config (mặc định: tất cả trừ ablation)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--width", type=int, default=300)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    dataset = next(d for d in config["datasets"] if d["name"] == args.dataset)
    methods = [m for m in config["methods"] if (m["name"] in args.methods if args.methods else "ablation" not in m["name"])]
    relative = Path(args.image)
    image = read_rgb(Path(dataset["input"]) / relative)
    target = read_rgb(Path(dataset["target"]) / relative)
    size = max(24, min(image.shape[:2]) // 7)
    boxes = zoom_boxes(image, target, size)
    font, small = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 15)
    cells = []
    for method in methods:
        result = run_method(method, dataset["name"], image, relative)
        if result is None:
            continue
        label = "Ours (project)" if method.get("ours") else method["name"].replace(" (OSR-tuned)", "")
        cells.append(column(result[0], boxes, size, args.width, label,
                            f"{psnr(result[0], target):.2f} dB / {ssim(result[0], target):.3f}", font, small))
    cells.append(column(target, boxes, size, args.width, "Target", "PSNR / SSIM", font, small))
    gap = 10
    figure = Image.new("RGB", (len(cells) * (args.width + gap) - gap, max(c.height for c in cells)), "white")
    for i, c in enumerate(cells):
        figure.paste(c, (i * (args.width + gap), 0))
    output = args.output or Path(f"report/figures/shadow_example_{args.dataset.lower()}_{relative.stem}.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.save(output, quality=92)
    print(output)


if __name__ == "__main__":
    main()
