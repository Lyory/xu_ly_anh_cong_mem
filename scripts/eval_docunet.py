"""Chấm một thư mục output trên DocUNet (MS-SSIM, LD, AD) bằng code MATLAB gốc chạy trong Octave/Docker.

Cần chạy `bash scripts/docunet/setup.sh` một lần trước. Output đặt tên <k>_<m>.png như UVDoc.
"""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/public/docunet"


def run_chunk(pred, out, ks):
    ks_str = "[" + " ".join(map(str, ks)) + "]"
    command = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{DATA}:/data", "-v", f"{pred}:/pred", "-v", f"{out.parent}:/out",
               "-v", f"{ROOT / 'scripts/docunet'}:/code", "docunet-octave",
               "octave", "--no-gui", "-q", "--eval",
               f"pkg load image; addpath(genpath('/data/eval_octave')); addpath('/code'); "
               f"eval_docunet('/data/scan', '/pred', '/out/{out.name}', {ks_str})"]
    subprocess.run(command, check=False, capture_output=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pred", type=Path, help="Thư mục chứa <k>_<m>.png")
    parser.add_argument("--output", type=Path, required=True, help="CSV kết quả từng ảnh")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pred, output = args.pred.resolve(), args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    chunks = [list(range(1, 66))[i::args.workers] for i in range(args.workers)]
    parts = [output.with_name(f".{output.stem}_part{i}.csv") for i in range(args.workers)]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run_chunk, [pred] * args.workers, parts, chunks))
    rows = []
    for part in parts:
        if part.exists():
            rows += [line.split(",") for line in part.read_text().split()]
            part.unlink()
    rows.sort(key=lambda r: (int(r[0]), int(r[1])))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "ad", "ms_ssim", "ld"])
        writer.writerows([[f"{r[0]}_{r[1]}", *r[2:]] for r in rows])
    values = np.array([[float(x) for x in r[2:]] for r in rows])
    print(f"{len(rows)} images  MS-SSIM={values[:, 1].mean():.4f}  LD={values[:, 2].mean():.3f}  AD={values[:, 0].mean():.4f}")


if __name__ == "__main__":
    main()
