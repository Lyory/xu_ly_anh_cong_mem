"""Sinh tập test theo từng loại suy giảm từ thư mục ảnh sạch, mỗi loại một thư mục.

Mỗi thư mục có input/ (ảnh đã suy giảm), target -> ../clean (GT) và manifest.json
ghi tham số. Mức suy giảm cố định để kết quả các lần chạy so sánh được.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from src.utils import image_files, read_rgb, write_rgb
from src.classical.filters import convolve2d, gaussian_filter
from src.classical.frequency import motion_psf
from src.data.degradations import add_shadow, add_warp


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def jpeg(img, quality):
    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def salt_pepper(img, rng, amount):
    out, mask = img.copy(), rng.random(img.shape[:2])
    out[mask < amount / 2], out[mask > 1 - amount / 2] = 0, 255
    return out


def disk(radius):
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = (x * x + y * y <= radius * radius).astype(np.float32)
    return kernel / kernel.sum()


def motion(img, rng, length):
    kernel = motion_psf(length, rng.uniform(0, 180))
    return to_uint8(convolve2d(img, kernel / kernel.sum()))


# tên thư mục -> (tham số ghi vào manifest, hàm suy giảm)
SETS = {
    "gaussian_noise": ({"sigma": 15}, lambda im, rng: to_uint8(im + rng.normal(0, 15, im.shape))),
    "salt_pepper": ({"amount": .02}, lambda im, rng: salt_pepper(im, rng, .02)),
    "jpeg": ({"quality": 30}, lambda im, rng: jpeg(im, 30)),
    "gaussian_blur": ({"sigma": 1.5, "size": 7}, lambda im, rng: to_uint8(gaussian_filter(im, 1.5, 7))),
    "motion_blur": ({"length": 9, "angle": "uniform(0,180)"}, lambda im, rng: motion(im, rng, 9)),
    "defocus_blur": ({"radius": 3}, lambda im, rng: to_uint8(convolve2d(im, disk(3)))),
    "shadow_synthetic": ({"function": "src.data.degradations.add_shadow"}, lambda im, rng: add_shadow(im, rng)),
}
# Suy giảm kết hợp trên cùng ảnh, theo thứ tự vật lý: bóng trên giấy → mờ quang học → nhiễu cảm biến.
# Không nằm trong SETS để scripts/tune_auto.py (dò ngưỡng theo từng loại riêng) không đổi.
COMBINED_PARAMS = {"shadow": "add_shadow", "blur": "motion 9 px | defocus r=3 | gaussian sigma=1.5 (chọn ngẫu nhiên)",
                   "noise_sigma": 10}
BLURS = {"motion_blur": SETS["motion_blur"][1], "defocus_blur": SETS["defocus_blur"][1],
         "gaussian_blur": SETS["gaussian_blur"][1]}


# Mức nhẹ (_light) và nặng (_heavy) cho bảng theo mức độ; mức vừa là các tập trong SETS.
SEVERITY = {
    "gaussian_noise": {"light": ({"sigma": 5}, lambda im, rng: to_uint8(im + rng.normal(0, 5, im.shape))),
                       "heavy": ({"sigma": 30}, lambda im, rng: to_uint8(im + rng.normal(0, 30, im.shape)))},
    "salt_pepper": {"light": ({"amount": .01}, lambda im, rng: salt_pepper(im, rng, .01)),
                    "heavy": ({"amount": .05}, lambda im, rng: salt_pepper(im, rng, .05))},
    "jpeg": {"light": ({"quality": 50}, lambda im, rng: jpeg(im, 50)),
             "heavy": ({"quality": 10}, lambda im, rng: jpeg(im, 10))},
    "gaussian_blur": {"light": ({"sigma": 1, "size": 7}, lambda im, rng: to_uint8(gaussian_filter(im, 1, 7))),
                      "heavy": ({"sigma": 2.5, "size": 15}, lambda im, rng: to_uint8(gaussian_filter(im, 2.5, 15)))},
    "motion_blur": {"light": ({"length": 5, "angle": "uniform(0,180)"}, lambda im, rng: motion(im, rng, 5)),
                    "heavy": ({"length": 15, "angle": "uniform(0,180)"}, lambda im, rng: motion(im, rng, 15))},
    "defocus_blur": {"light": ({"radius": 2}, lambda im, rng: to_uint8(convolve2d(im, disk(2)))),
                     "heavy": ({"radius": 5}, lambda im, rng: to_uint8(convolve2d(im, disk(5))))},
}
SEVERITY_SETS = {f"{name}_{level}": spec for name, levels in SEVERITY.items() for level, spec in levels.items()}


def combined(img, rng):
    """Bóng + một loại mờ ngẫu nhiên + nhiễu Gaussian σ = 10; trả ảnh và tên loại mờ đã dùng."""
    kind = str(rng.choice(list(BLURS)))
    image = BLURS[kind](add_shadow(img, rng).astype(np.float32), rng)
    return to_uint8(image + rng.normal(0, 10, image.shape)), kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/test"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    clean = args.root / "clean"
    files = image_files(clean)
    if not files or any(p.suffix != ".png" for p in files):
        # input ghi PNG cùng tên với GT; GT dạng JPG sẽ lệch tên và thêm nén.
        parser.error(f"{clean} must contain PNG images only")
    for name, (params, degrade) in [*SETS.items(), ("warp", ({"strength": .07}, None)),
                                    ("combined", (COMBINED_PARAMS, None)), *SEVERITY_SETS.items()]:
        folder = args.root / name
        if folder.exists():
            print(f"skip {name}: already exists")
            continue
        rng = np.random.default_rng(args.seed)
        blur_kinds = {}
        for path in files:
            relative = path.relative_to(clean)
            image = read_rgb(path)
            if name == "warp":
                image, bmap = add_warp(image, rng, strength=params["strength"])
                (folder / "bmap" / relative).parent.mkdir(parents=True, exist_ok=True)
                np.save(folder / "bmap" / relative.with_suffix(".npy"), bmap, allow_pickle=False)
            elif name == "combined":
                image, blur_kinds[str(relative)] = combined(image, rng)
            else:
                image = degrade(image, rng)
            write_rgb(folder / "input" / relative, image)
        (folder / "target").symlink_to(Path("..") / "clean")
        (folder / "manifest.json").write_text(json.dumps(
            {"source": str(clean), "seed": args.seed, "params": params, "count": len(files),
             **({"blur_kind": blur_kinds} if blur_kinds else {})}, indent=2, ensure_ascii=False))
        print(f"{name}: {len(files)} images")


if __name__ == "__main__":
    main()
