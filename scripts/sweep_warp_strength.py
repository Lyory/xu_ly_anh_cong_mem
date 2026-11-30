"""Kịch bản 1: đo sai số nắn ảnh khi tăng dần độ cong tổng hợp."""
import argparse
import csv
from pathlib import Path
from scripts.dataset_common import generate
from scripts.evaluate import evaluate
from src.pipeline import LOCAL_UVDOC

STRENGTHS = (0., .02, .04, .06, .08, .10, .12)
# Chỉ bật bước nắn để sai số phản ánh riêng phần hình học.
DEWARP_ONLY = {"shadow": False, "denoise": False, "deblur": False}
# Bảng màu phân loại mặc định, mỗi phương pháp giữ cố định một màu và một marker.
STYLES = {"input": ("#2a78d6", "o"), "classical": ("#eb6834", "s"),
          "uvdoc": ("#1baf7a", "^")}
METRICS = (("ld_map_epe_px", "Sai số backward map (px, thấp hơn là tốt)"),
           ("ssim", "SSIM với ảnh sạch (cao hơn là tốt)"))


def configurations():
    """Danh sách phương pháp so sánh; UVDoc chỉ thêm khi có trọng số cục bộ."""
    items = [{"name": "input"},
             {"name": "classical", "options": {"mode": "classical", "modules": DEWARP_ONLY}}]
    if (LOCAL_UVDOC / "model" / "best_model.pkl").is_file():
        items.append({"name": "uvdoc", "backend_config": "configs/pretrained.example.yaml",
                      "options": {"mode": "classical", "modules": DEWARP_ONLY}})
    return items


def plot(rows, path):
    """Vẽ mỗi chỉ số một biểu đồ, trục hoành là độ cong, mỗi phương pháp một đường."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(METRICS), figsize=(11, 4.2))
    for ax, (metric, title) in zip(axes, METRICS):
        for name in dict.fromkeys(row["configuration"] for row in rows):
            points = [(row["strength"], row[metric]) for row in rows
                      if row["configuration"] == name and row[metric] not in ("", None)]
            if not points:
                continue
            x, y = zip(*points)
            color, marker = STYLES.get(name, ("#555555", "x"))
            ax.plot(x, [float(v) for v in y], color=color, marker=marker, markersize=6, linewidth=2, label=name)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("strength (biên độ cong)")
        ax.grid(color="#e4e4e0", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=Path("data/raw_clean"))
    parser.add_argument("--work", type=Path, default=Path("data/synthetic/warp_sweep"))
    parser.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=Path("report/tables/warp_sweep.csv"))
    parser.add_argument("--figure", type=Path, default=Path("report/figures/warp_sweep.png"))
    args = parser.parse_args()
    items = configurations()
    combined = []
    for strength in args.strengths:
        folder = args.work / f"strength_{strength:.2f}"
        # Cùng seed nên mỗi mức chỉ khác biên độ cong; phối cảnh ngẫu nhiên giữ nguyên.
        if not (folder / "manifest.json").exists():
            generate("warp", ["--clean", str(args.clean), "--output", str(folder), "--variants", str(args.variants),
                              "--size", str(args.size), "--seed", str(args.seed), "--strength", str(strength)])
        split = folder / args.split
        table = args.output.parent / "warp_sweep" / f"strength_{strength:.2f}.csv"
        evaluate(split / "input", table, items, split / "target", split / "bmap")
        with table.with_name(table.stem + "_summary.csv").open(encoding="utf-8") as stream:
            combined += [{"strength": strength, **row} for row in csv.DictReader(stream)]
        print(f"strength={strength:.2f} done")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    plot(combined, args.figure)
    print(f"Saved {args.output} and {args.figure}")


if __name__ == "__main__":
    main()
