"""Chương 3: sơ đồ khối, lưu đồ Auto (Graphviz) và hình minh họa cơ chế bên trong từng thuật toán.

    python -m scripts.report_ch3_methods      # hình: report/figures/ch3/

Các hình minh họa gọi trực tiếp hàm trong src/, cùng tham số mặc định với pipeline.
"""
import subprocess
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.classical.binarize import clahe, gaussian_adaptive_threshold, sauvola_threshold
from src.classical.deblur import _optical_transfer, disk_psf, gaussian_psf
from src.classical.denoise import bilateral_filter, median_filter
from src.classical.deskew import deskew, estimate_skew, rotate
from src.classical.detect_document import detect_document
from src.classical.dewarp_classic import dewarp_classic, text_line_curvature, textline_curves
from src.classical.edge_detection import detect_edges, otsu_threshold
from src.classical.filters import gaussian_filter, mean_filter, morphological_close
from src.classical.frequency import motion_psf
from src.classical.paper_segmentation import segment_central_paper
from src.classical.scan import rectify_paper
from src.classical.shadow_removal import estimate_background, remove_shadow
from src.diagnose import AUTO_THRESHOLDS, DEFOCUS_MIN_CEPSTRUM, GAUSSIAN_DECONV_SHARPNESS
from src.utils import image_files, read_rgb

FIG = Path("report/figures/ch3")
OSR = Path("data/tune/shadow_osr")
DOCUNET_1 = Path("data/test/warp_docunet/input/1_1 copy.png")

BLOCK = r"""
digraph G {
  rankdir=TB; nodesep=.25; ranksep=.32; fontname="DejaVu Sans";
  node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="DejaVu Sans", fontsize=11];
  edge [fontname="DejaVu Sans", fontsize=9];
  input [label="Ảnh chụp tài liệu (RGB)", fillcolor="#dde7f5"];
  pre [label="Tiền xử lý\nxoay EXIF · giới hạn cạnh dài 1800/2600 px"];
  diag [label="Chẩn đoán (Auto)\nσ nhiễu · % xung · độ sắc biên · cepstrum", fillcolor="#fff2cc"];
  subgraph cluster_geo { label="Khối hình học"; style="rounded,dashed"; color="#6a8caf"; fontname="DejaVu Sans";
    seg [label="Phân đoạn tờ giấy\nngưỡng sáng theo hàng → GrabCut"];
    mesh [label="Lưới nội suy theo 4 mép cong\n(remap; homography nếu lưới gập)"];
    rules [label="Nắn theo đường kẻ biểu mẫu/bảng"];
    uvdoc [label="UVDoc pretrained\n(chỉ nhận khi có lợi)", fillcolor="#e6d9f2"];
    quad [label="Canny → đóng hình thái → contour\n→ approxPolyDP → homography"];
    skew [label="Chỉnh nghiêng Hough"];
    dewarp [label="Nắn dòng chữ\nđa thức bậc 2"];
  }
  subgraph cluster_photo { label="Khối quang học"; style="rounded,dashed"; color="#7a9a5a"; fontname="DejaVu Sans";
    den [label="Khử nhiễu\nmedian / bilateral"];
    deb [label="Khử mờ\nWiener (PSF theo chẩn đoán) / unsharp"];
    shadow [label="Khử bóng / làm trắng giấy\nI / B (nền ước lượng)"];
    order [shape=note, fillcolor="#ffffff", fontsize=9, label="Thứ tự theo chế độ (src/pipeline.py):\l• Auto: khử nhiễu → khử mờ → làm trắng giấy\l• Cổ điển: khử bóng → khử nhiễu → làm nét\l• Quét: làm trắng giấy → unsharp nhẹ (không khử nhiễu)\l"];
  }
  style [label="Kiểu xuất\nMagic Color · Soft B/W · Sauvola"];
  ocr [label="OCR Tesseract · PDF có lớp chữ", fillcolor="#dde7f5"];
  input -> pre -> diag;
  diag -> seg [label="scan / auto"];
  diag -> quad [label="classical"];
  seg -> mesh -> rules -> uvdoc;
  seg -> quad [label="không tách được giấy (auto)", style=dashed];
  quad -> seg [label="không thấy tứ giác (classical:\nkhông UVDoc, vẫn chỉnh nghiêng + nắn dòng)", style=dashed];
  quad -> skew -> dewarp;
  uvdoc -> den; dewarp -> den;
  den -> deb -> shadow -> style -> ocr;
}
"""

AUTO = r"""
digraph A {
  rankdir=TB; nodesep=.3; ranksep=.3; fontname="DejaVu Sans";
  node [fontname="DejaVu Sans", fontsize=10, style=filled, fillcolor="#f2f2f2"];
  edge [fontname="DejaVu Sans", fontsize=9];
  s [label="Ảnh vào → tiền xử lý → ảnh phân tích (cạnh dài ≤ 1000 px, xám)", shape=box, style="rounded,filled", fillcolor="#dde7f5"];
  p1 [label="Tách được tờ giấy?\n(phủ 23–98 % ảnh, chứa tâm)", shape=diamond, fillcolor="#fff2cc"];
  g1 [label="Lưới 4 mép + đường kẻ\n+ UVDoc trên khung bao giấy\n(nhận khi dòng chữ thẳng hơn)", shape=box];
  p0 [label="UVDoc trên cả ảnh:\ndòng chữ thẳng hơn?", shape=diamond, fillcolor="#fff2cc"];
  g0 [label="Nhận ảnh UVDoc", shape=box];
  p2 [label="Có tứ giác Canny\nbên ngoài tối hơn bên trong?", shape=diamond, fillcolor="#fff2cc"];
  g2 [label="Homography + chỉnh nghiêng Hough", shape=box];
  g3 [label="Không cắt trang,\nchỉ chỉnh nghiêng Hough", shape=box];
  n1 [label="% điểm xung > IMPULSE?", shape=diamond, fillcolor="#fff2cc"];
  n2 [label="σ nhiễu > SIGMA?", shape=diamond, fillcolor="#fff2cc"];
  med [label="Lọc trung vị 3×3", shape=box]; bil [label="Lọc song phương d = 9\nσ_color = 2,5 · 1,45 · σ ước lượng", shape=box]; non [label="Không khử nhiễu", shape=box];
  m [label="Đo độ mờ trên ảnh đã khử nhiễu\n(NLM h = 1,2 · 1,45 · σ ước lượng, khi có nhiễu Gaussian)", shape=box, fillcolor="#e2f0d9"];
  b1 [label="Chấm âm cepstrum\nspot > SPOT (có nhiễu: SPOTN)?", shape=diamond, fillcolor="#fff2cc"];
  b2 [label="Độ sắc biên < SHARP\n(có nhiễu: SHARPN)?", shape=diamond, fillcolor="#fff2cc"];
  b3 [label="Vòng âm cepstrum\nđáy ≥ RING px và độ sâu > DEPTH?", shape=diamond, fillcolor="#fff2cc"];
  b4 [label="Độ sắc < GATE\nhoặc có nhiễu?", shape=diamond, fillcolor="#fff2cc"];
  wm [label="Wiener, PSF vệt thẳng\ndài L, hướng θ (K = 0,01; có nhiễu 0,1)", shape=box];
  wd [label="Wiener, PSF đĩa\nr = (đáy + 1)/2 (K = 0,01; có nhiễu 0,1)", shape=box];
  wg [label="Wiener, PSF Gaussian\nσ = 1,5 (K = 0,02; có nhiễu 0,1)", shape=box];
  us [label="Không làm nét", shape=box];
  ng [label="Không giải chập (mờ nhẹ)", shape=box];
  w [label="Làm trắng giấy (whiten_paper) → kiểu xuất", shape=box, style="rounded,filled", fillcolor="#dde7f5"];
  s -> p1; p1 -> g1 [label="có"]; p1 -> p0 [label="không"];
  p0 -> g0 [label="có"]; p0 -> p2 [label="không"]; g0 -> n1;
  p2 -> g2 [label="có"]; p2 -> g3 [label="không"];
  g1 -> n1; g2 -> n1; g3 -> n1;
  n1 -> med [label="có"]; n1 -> n2 [label="không"];
  n2 -> bil [label="có"]; n2 -> non [label="không"];
  med -> m; bil -> m; non -> m; m -> b1;
  b1 -> wm [label="có"]; b1 -> b2 [label="không"];
  b2 -> b3 [label="có"]; b2 -> us [label="không"];
  b3 -> wd [label="có"]; b3 -> b4 [label="không"];
  b4 -> wg [label="có"]; b4 -> ng [label="không"];
  wm -> w; wd -> w; wg -> w; us -> w; ng -> w;
}
"""


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)
    print(FIG / name)


def off(ax, title=None):
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def graphviz(source, name):
    subprocess.run(["dot", "-Tpng", "-Gdpi=170", "-o", str(FIG / name)], input=source.encode(), check=True)
    print(FIG / name)


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def fig_segmentation():
    image = read_rgb(DOCUNET_1)
    scale = 640 / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    edges = detect_edges(small, "canny")
    closed = morphological_close(edges, (5, 5))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    biggest = max(contours, key=cv2.contourArea)
    quad = cv2.approxPolyDP(biggest, .02 * cv2.arcLength(biggest, True), True).reshape(-1, 2)
    mask = segment_central_paper(small)
    paper, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(paper, key=cv2.contourArea).reshape(-1, 2)
    directions = np.float32([[-1, 1, 1, -1], [-1, -1, 1, 1]])
    corners = points[np.argmax((points / small.shape[1::-1]) @ directions, axis=0)]
    page, geometry = rectify_paper(image, None)
    fig, axes = plt.subplots(1, 6, figsize=(21, 5.2))
    axes[0].imshow(small), off(axes[0], "(a) Ảnh vào (thu về 640 px)")
    axes[1].imshow(edges, cmap="gray"), off(axes[1], "(b) Biên Canny (trễ 40/120)")
    axes[2].imshow(closed, cmap="gray")
    axes[2].plot(*np.vstack([biggest.reshape(-1, 2), biggest.reshape(-1, 2)[:1]]).T, "c-", lw=1)
    axes[2].plot(*np.vstack([quad, quad[:1]]).T, "y-o", lw=1.5, ms=3)
    found = detect_document(image) is not None
    off(axes[2], f"(c) Đóng hình thái 5×5 + contour lớn nhất\napproxPolyDP: {len(quad)} đỉnh → "
                 f"{'nhận tứ giác' if found else 'loại (không đủ điều kiện)'}")
    axes[3].imshow(mask, cmap="gray"), off(axes[3], "(d) Mặt nạ giấy: ngưỡng sáng theo hàng\n→ hạt giống → GrabCut → đóng 31×31")
    axes[4].imshow(small), axes[4].plot(points[:, 0], points[:, 1], "r-", lw=1.2)
    axes[4].plot(corners[:, 0], corners[:, 1], "yo", ms=7)
    off(axes[4], "(e) Đường bao + 4 góc (cực trị theo\nhướng ±x±y); 4 cung mép giữa các góc")
    axes[5].imshow(page), off(axes[5], f"(f) Nắn theo lưới 4 mép ({geometry['method']})")
    fig.suptitle("3.2 Phát hiện và phân đoạn vùng tài liệu (DocUNet 1_1)", fontsize=13)
    save(fig, "3_2_phan_doan_tai_lieu.png")


def fig_deskew():
    clean = np.rot90(read_rgb(image_files(Path("data/test/clean"))[30]), 2).copy()  # Jung lộn ngược sẵn
    tilted = rotate(clean, -7)
    edges = detect_edges(tilted)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=30, minLineLength=max(20, tilted.shape[1] // 8), maxLineGap=15)
    angles = [((np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 180 - 90) for x1, y1, x2, y2 in lines[:, 0]]
    kept = [a for a in angles if abs(a) <= 12]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(tilted)
    for x1, y1, x2, y2 in lines[:, 0][:120]:
        axes[0].plot([x1, x2], [y1, y2], "r-", lw=.7)
    off(axes[0], f"(a) Ảnh nghiêng 7° + đoạn thẳng HoughLinesP ({len(lines)} đoạn)")
    axes[1].hist(kept, 48, range=(-12, 12), color="0.4")
    axes[1].axvline(np.median(kept), color="r", label=f"trung vị = {np.median(kept):.2f}°")
    axes[1].set(title="(b) Phân bố góc đoạn thẳng (|góc| ≤ 12°)", xlabel="góc (độ)", ylabel="số đoạn"), axes[1].legend()
    g = gray(tilted)
    mask = np.where(g > otsu_threshold(g), 0, 255).astype(np.uint8)
    candidates = np.arange(-12, 12.25, .5)
    h, w = mask.shape
    scores = [np.var(cv2.warpAffine(mask, cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), a, 1), (w, h)).sum(1).astype(np.float64))
              for a in candidates]
    axes[2].plot(candidates, np.array(scores) / max(scores), "k")
    axes[2].axvline(estimate_skew(tilted, "projection"), color="r", ls="--",
                    label=f"projection profile: {estimate_skew(tilted, 'projection'):.1f}°")
    axes[2].set(title="(c) Phương sai profile chiếu theo góc xoay thử", xlabel="góc bù (độ)", ylabel="phương sai (chuẩn hóa)")
    axes[2].legend()
    corrected, angle = deskew(tilted, "hough")
    axes[3].imshow(corrected), off(axes[3], f"(d) Sau khi xoay bù {angle:+.2f}° (Hough)")
    fig.suptitle("3.3 Chỉnh nghiêng: Hough (mặc định) và projection profile (ảnh Jung xoay 180° rồi nghiêng 7°)", fontsize=13)
    save(fig, "3_3a_chinh_nghieng.png")


def fig_dewarp():
    warp = Path("data/test/warp")
    name = image_files(warp / "input")[5].name
    image = np.rot90(read_rgb(warp / "input" / name), 2).copy()  # Jung lộn ngược sẵn
    output, grid = dewarp_classic(image, return_map=True)
    h, w = image.shape[:2]
    correction = (grid[..., 1] + 1) * (h - 1) / 2 - np.arange(h)[:, None]
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.5))
    axes[0].imshow(image)
    for position, offset in textline_curves(image):
        axes[0].plot(np.arange(w), position + offset, lw=1)
    before, after = text_line_curvature(image), text_line_curvature(output)
    off(axes[0], f"(a) Dòng chữ dài được khớp đa thức bậc 2\n(độ cong {before['curvature_px']:.2f} px)")
    im = axes[1].imshow(correction, cmap="coolwarm", vmin=-np.abs(correction).max(), vmax=np.abs(correction).max())
    fig.colorbar(im, ax=axes[1], fraction=.04), off(axes[1], "(b) Độ dời dọc Δy(x, y) nội suy giữa các dòng")
    axes[2].imshow(output), off(axes[2], f"(c) Sau dewarp_classic (độ cong {after['curvature_px']:.2f} px)")
    axes[3].imshow(np.rot90(read_rgb(warp / "target" / name), 2)), off(axes[3], "(d) GT phẳng")
    fig.suptitle(f"3.3 Nắn dòng chữ cổ điển trên ảnh cong tổng hợp ({name}): chỉ sửa được cong dọc (ảnh xoay 180° cho dễ đọc)", fontsize=13)
    save(fig, "3_3b_nan_dong_chu.png")


def fig_shadow():
    image = read_rgb(OSR / "input" / "011_011.jpg")
    low = cv2.pyrDown(image.astype(np.float32))
    band = image.astype(np.float32) - cv2.pyrUp(low, dstsize=image.shape[1::-1])
    background = estimate_background(np.clip(low, 0, 255).astype(np.uint8), kernel_ratio=.08, dilate_size=3).astype(np.float32)
    paper = np.percentile(background.reshape(-1, 3), 80, axis=0)
    gain = (paper / np.maximum(background, 8)).mean(2)
    h, w = gray(image).shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes[0, 0].imshow(image), off(axes[0, 0], "(a) Ảnh có bóng I")
    axes[0, 1].imshow(np.clip(low, 0, 255).astype(np.uint8)), off(axes[0, 1], "(b) Dải thấp G₁ = pyrDown(I)")
    axes[0, 2].imshow(np.abs(band).mean(2), cmap="gray_r", vmax=40), off(axes[0, 2], "(c) Dải cao |I − pyrUp(G₁)|: nét chữ")
    axes[0, 3].imshow(background.astype(np.uint8)), off(axes[0, 3], "(d) Nền B: giãn nở 3×3 + trung vị (8 % cạnh)")
    im = axes[1, 0].imshow(gain, cmap="viridis")
    fig.colorbar(im, ax=axes[1, 0], fraction=.03), off(axes[1, 0], "(e) Hệ số g = P / B (P = phân vị 80 của B)")
    axes[1, 1].imshow(remove_shadow(image, "frequency")), off(axes[1, 1], "(f) Kết quả đa dải: G₁·g ⊕ dải cao·g")
    radius = np.linspace(0, .1, 200)
    for cutoff in [.01, .025, .05]:
        axes[1, 2].plot(radius, 1 - np.exp(-radius ** 2 / (2 * cutoff ** 2)), label=f"D₀ = {cutoff}")
    axes[1, 2].set(title="(g) Bộ lọc đồng hình: H = 1 − exp(−D²/2D₀²)\ntrên log ảnh (mặc định D₀ = 0,025)",
                   xlabel="tần số D (chu kỳ/pixel)", ylabel="|H|"), axes[1, 2].legend(fontsize=8)
    axes[1, 3].imshow(remove_shadow(image, "homomorphic")), off(axes[1, 3], "(h) Kết quả lọc đồng hình")
    fig.suptitle("3.4 Khử bóng: mô hình I = L·R, ước lượng L từ dải thấp", fontsize=13)
    save(fig, "3_4_khu_bong_da_dai.png")


def fig_edge_preservation():
    rng = np.random.default_rng(1)
    step = np.where(np.arange(120) < 60, 60, 200).astype(np.float32)
    clean = np.tile(step, (40, 1))
    noisy = np.clip(clean + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
    rgb = np.repeat(noisy[..., None], 3, 2)
    outputs = {"Trung bình 5×5": mean_filter(rgb, 5), "Gaussian σ=1,5": gaussian_filter(rgb, 1.5, 7),
               "Trung vị 5×5": median_filter(rgb, 5), "Song phương (mặc định d=5, σr=25, σs=3)": bilateral_filter(rgb)}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    axes[0].plot(noisy[20], color="0.7", lw=.8, label="có nhiễu σ=15")
    axes[0].plot(step, "k--", lw=1, label="biên lý tưởng")
    for label, output in outputs.items():
        axes[0].plot(output[20, :, 0], lw=1.3, label=label)
    axes[0].set(xlim=(40, 80), title="(a) Profile qua biên bậc sau mỗi bộ lọc", xlabel="x", ylabel="mức xám")
    axes[0].legend(fontsize=7)
    y, x = np.mgrid[-4:5, -4:5]
    spatial = np.exp(-(x ** 2 + y ** 2) / (2 * 3 ** 2))
    patch = noisy[16:25, 55:64].astype(np.float32)
    center = patch[4, 4]
    rangew = np.exp(-(patch - center) ** 2 / (2 * 25 ** 2))
    axes[1].imshow(spatial * rangew, cmap="viridis"), off(axes[1], "(b) Trọng số song phương tại điểm sát biên\n"
                                                                    "w = exp(−‖p−q‖²/2σs²)·exp(−(I_p−I_q)²/2σr²)")
    edge_width = {}
    for label, output in outputs.items():
        profile = output[:, :, 0].mean(0)
        edge_width[label] = int(((profile > 60 + .1 * 140) & (profile < 60 + .9 * 140)).sum())
    noise_left = {label: float(output[:, 5:50, 0].std()) for label, output in outputs.items()}
    labels = list(outputs)
    axes[2].bar(np.arange(len(labels)) - .2, [edge_width[k] for k in labels], .4, label="độ rộng biên 10–90 % (px)")
    axes[2].bar(np.arange(len(labels)) + .2, [noise_left[k] for k in labels], .4, label="σ nhiễu còn lại (vùng phẳng)")
    axes[2].set_xticks(range(len(labels)), labels, rotation=15, fontsize=8)
    axes[2].set(title="(c) Đánh đổi khử nhiễu ↔ làm nhòe biên"), axes[2].legend(fontsize=8)
    fig.suptitle("3.5 Cơ chế bảo toàn biên: bilateral và trung vị giữ biên bậc, lọc tuyến tính làm nhòe", fontsize=13)
    save(fig, "3_5_bao_toan_bien.png")


def fig_wiener():
    psfs = {"Gaussian σ=1,5": gaussian_psf(9, 1.5), "Đĩa r=3": disk_psf(3), "Chuyển động L=9, 0°": motion_psf(9, 0)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for col, (label, psf) in enumerate(psfs.items()):
        axes[0, col].imshow(psf, cmap="gray"), off(axes[0, col], f"PSF {label}")
        otf = np.abs(_optical_transfer(psf / psf.sum(), (256, 256)))[0][:128]
        frequency = np.arange(128) / 256
        axes[1, col].plot(frequency, otf, "k", lw=1.5, label="|H| (OTF)")
        for k in [.001, .01, .1]:
            axes[1, col].plot(frequency, otf / (otf ** 2 + k), lw=1, label=f"Wiener |H|/(|H|²+K), K={k}")
        axes[1, col].set(title=f"Đáp ứng tần số theo trục ngang · {label}", xlabel="tần số (chu kỳ/pixel)", ylim=(0, 6))
        axes[1, col].legend(fontsize=7)
    fig.suptitle("3.6 Giải chập Wiener: G = H*/(|H|² + K). K chặn khuếch đại tại điểm không của OTF "
                 "(PSF đĩa/chuyển động có điểm không, Gaussian thì không)", fontsize=12)
    save(fig, "3_6_wiener.png")


def fig_binarize_ocr():
    image = read_rgb(OSR / "input" / "011_011.jpg")
    g = gray(image)
    otsu = np.where(g > otsu_threshold(g), 255, 0).astype(np.uint8)
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2))
    panels = [(image, "(a) Ảnh có bóng"), (otsu, "(b) Ngưỡng toàn cục Otsu"),
              (gaussian_adaptive_threshold(g, 31, 8), "(c) Ngưỡng thích nghi Gaussian 31×31"),
              (sauvola_threshold(image)[..., 0], "(d) Sauvola: T = m(1 + k(s/R − 1))"),
              (clahe(image), "(e) CLAHE (clip 2, lưới 8×8)")]
    for ax, (picture, title) in zip(axes, panels):
        ax.imshow(picture, cmap="gray" if picture.ndim == 2 else None), off(ax, title)
    fig.suptitle("3.8 Tăng tương phản và nhị phân hóa cục bộ trên ảnh có bóng (OSR 011_011)", fontsize=13)
    save(fig, "3_8a_nhi_phan_hoa.png")
    try:
        import pytesseract
    except ImportError:
        return
    restored = Path("outputs/report/docunet/auto/1_1.png")
    if not restored.exists():
        print("bỏ qua hình OCR: chưa chạy report_experiments docunet-run")
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5))
    for ax, picture, title in [(axes[0], read_rgb(DOCUNET_1), "Ảnh chụp gốc"), (axes[1], read_rgb(restored), "Sau chế độ Tự động")]:
        data = pytesseract.image_to_data(picture, lang="eng", config="--psm 3", output_type=pytesseract.Output.DICT)
        ax.imshow(picture)
        confident = [c for c, t in zip(data["conf"], data["text"]) if t.strip() and float(c) >= 0]
        for x, y, w, h, c, t in zip(data["left"], data["top"], data["width"], data["height"], data["conf"], data["text"]):
            if t.strip() and float(c) >= 0:
                color = plt.cm.RdYlGn(float(c) / 100)
                ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, color=color, lw=.8))
        off(ax, f"{title}: {len(confident)} từ, độ tin cậy trung bình {np.mean(confident):.0f}")
    fig.suptitle("3.8 OCR Tesseract (eng, psm 3): khung từ tô màu theo độ tin cậy (đỏ thấp → xanh cao)", fontsize=12)
    save(fig, "3_8b_ocr_khung_tu.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    graphviz(BLOCK, "3_1_so_do_khoi.png")
    values = {"IMPULSE": f"{AUTO_THRESHOLDS['impulse_percent']} %", "SIGMA": AUTO_THRESHOLDS["noise_sigma"],
              "SPOTN": AUTO_THRESHOLDS["motion_spot_noisy"], "SPOT": AUTO_THRESHOLDS["motion_spot"],
              "SHARPN": AUTO_THRESHOLDS["edge_sharpness_noisy"], "SHARP": AUTO_THRESHOLDS["edge_sharpness"],
              "RING": DEFOCUS_MIN_CEPSTRUM, "DEPTH": AUTO_THRESHOLDS["ring_depth"], "GATE": GAUSSIAN_DECONV_SHARPNESS}
    auto = AUTO
    for key, value in values.items():  # khóa dài (SPOTN, SHARPN) thay trước khóa ngắn
        auto = auto.replace(key, str(value))
    graphviz(auto, "3_7_luu_do_auto.png")
    fig_segmentation()
    fig_deskew()
    fig_dewarp()
    fig_shadow()
    fig_edge_preservation()
    fig_wiener()
    fig_binarize_ocr()


if __name__ == "__main__":
    main()
