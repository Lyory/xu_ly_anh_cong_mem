"""Chạy các cấu hình của project trên ảnh crop của DocUNet, ghi <k>_<m>.png cho scripts/eval_docunet.py."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from src.utils import image_files, read_rgb, write_rgb

CONFIGS = ("input", "uvdoc", "classical_geometry", "scan_geometry", "scan_full")
_state = {}


def _runner(name):
    """Tạo hàm xử lý một ảnh cho cấu hình name (mỗi tiến trình tạo một lần)."""
    from src.pipeline import DocRestorer, LOCAL_UVDOC, _scan_dewarper
    if name == "input":
        return lambda img: (img, {})
    if name == "uvdoc":
        from src.models.pretrained_wrappers import UVDocWrapper
        model = UVDocWrapper(LOCAL_UVDOC, LOCAL_UVDOC / "model" / "best_model.pkl")
        return lambda img: (model(img), {})
    if name == "scan_geometry":
        from src.classical.scan import rectify_paper
        dewarper = _scan_dewarper("cpu")

        def scan_geometry(img):
            page, geometry = rectify_paper(img, dewarper)
            return (img, {"warning": "no paper"}) if page is None else (page, geometry)
        return scan_geometry
    if name == "classical_geometry":
        restorer = DocRestorer("classical", modules={"shadow": False, "denoise": False, "deblur": False})
    else:
        restorer = DocRestorer("scan", max_size=2600)

    def pipeline(img):
        result = restorer.restore(img)
        meta = result["metadata"]
        return result["image"], {"warnings": meta["warnings"],
                                 "geometry": meta.get("paper_geometry", {}).get("method"),
                                 "quad": "perspective_matrix" in meta}
    return pipeline


def process(job):
    name, path, output = job
    torch.set_num_threads(2)
    if name not in _state:
        _state[name] = _runner(name)
    image, info = _state[name](read_rgb(path))
    write_rgb(output / f"{path.stem.replace(' copy', '')}.png", image)
    return path.stem.replace(" copy", ""), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=Path("data/test/warp_docunet/input"))
    parser.add_argument("--output", type=Path, default=Path("outputs/docunet"))
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    files = image_files(args.crop)
    for name in args.configs:
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            log = dict(pool.map(process, [(name, path, folder) for path in files]))
        (folder / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
        print(f"{name}: {len(log)} images")


if __name__ == "__main__":
    main()
