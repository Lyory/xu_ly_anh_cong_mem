import argparse
from pathlib import Path
import tempfile
import gradio as gr
from src.pipeline import DocRestorer
from src.classical.preprocess import load_image
from src.utils import write_rgb


# Tên hiển thị của các bước trong gallery; khóa là tên bước trong pipeline.
STEP_NAMES = {
    "input": "Ảnh gốc",
    "preprocess": "Tiền xử lý",
    "perspective": "Cắt và nắn trang",
    "deskew": "Chỉnh nghiêng",
    "dewarp": "Giảm cong",
    "shadow": "Khử bóng",
    "denoise": "Khử nhiễu",
    "deblur": "Làm nét",
    "contrast": "Tăng tương phản",
    "binarize": "Nhị phân hóa",
    "scan_style": "Kiểu ảnh xuất",
}
MODE_NAMES = {"auto": "Tự động", "scan": "Quét tài liệu màu", "classical": "Cổ điển"}
STYLE_NAMES = {"magic-color": "Giữ màu (Magic Color)", "soft-bw": "Đen trắng mềm", "sauvola": "Nhị phân Sauvola"}
DENOISE_NAMES = {"median": "lọc trung vị (nhiễu muối tiêu)", "bilateral": "lọc song phương (nhiễu hạt)"}


def describe(metadata):
    """Diễn giải metadata thành đoạn văn ngắn cho người dùng thay vì hiện JSON."""
    lines = [f"**Chế độ:** {MODE_NAMES.get(metadata['mode'], metadata['mode'])}"
             f" — tổng thời gian **{metadata['elapsed_seconds']:.2f} giây**.", ""]
    geometry = metadata.get("paper_geometry")
    if geometry:
        text = "Đã tìm thấy tờ giấy, cắt nền và nắn theo mép giấy"
        if geometry.get("form_dewarper") == "uvdoc" or geometry.get("text_dewarper") == "uvdoc":
            text += ", có dùng UVDoc để nắn trang cong"
        if "form_rectification" in geometry or "table_rectification" in geometry:
            text += ", nắn thêm theo đường kẻ biểu mẫu/bảng"
        lines.append(f"- **Hình học:** {text}.")
    elif "perspective_matrix" in metadata:
        lines.append("- **Hình học:** tìm thấy 4 góc trang, đã nắn phối cảnh.")
    if "deskew_angle" in metadata:
        lines.append(f"- **Chỉnh nghiêng:** xoay {metadata['deskew_angle']:.1f}°.")
    plan = metadata.get("auto")
    if plan:
        scores = plan["scores"]
        if plan["denoise"]:
            lines.append(f"- **Nhiễu:** phát hiện nhiễu (độ lệch ước lượng {scores['noise_sigma']:.1f}, "
                         f"điểm muối tiêu {scores['impulse_percent']:.2f} %) → khử bằng {DENOISE_NAMES[plan['denoise']]}.")
        else:
            lines.append(f"- **Nhiễu:** ảnh sạch (độ lệch ước lượng {scores['noise_sigma']:.1f}) → bỏ qua khử nhiễu.")
        spec = plan["sharpen"]
        if plan["blur"] == "motion":
            lines.append(f"- **Độ nét:** phát hiện mờ do rung tay (vệt dài {spec['length']:.0f} px, hướng {spec['angle']:.0f}°) "
                         "→ giải chập Wiener theo đúng vệt rung.")
        elif plan["blur"] == "defocus":
            lines.append(f"- **Độ nét:** phát hiện mờ do lệch tiêu cự (bán kính {spec['radius']:.1f} px) "
                         "→ giải chập Wiener với PSF hình đĩa.")
        elif plan["blur"] == "gaussian" and spec:
            lines.append(f"- **Độ nét:** ảnh bị nhòe (độ sắc biên {scores['edge_sharpness']:.3f}) → giải chập Wiener với PSF Gaussian.")
        elif plan["blur"] == "gaussian":
            lines.append(f"- **Độ nét:** ảnh hơi nhòe (độ sắc biên {scores['edge_sharpness']:.3f}) → không giải chập "
                         "vì với mờ nhẹ Wiener gây răng cưa nhiều hơn lợi.")
        else:
            lines.append(f"- **Độ nét:** ảnh đủ nét (độ sắc biên {scores['edge_sharpness']:.3f}) → không làm nét.")
    if metadata.get("scan_style"):
        lines.append(f"- **Kiểu ảnh xuất:** {STYLE_NAMES.get(metadata['scan_style'], metadata['scan_style'])}.")
    steps = [f"{STEP_NAMES.get(name, name)} {seconds:.2f} s" for name, seconds in metadata["timings"].items()]
    lines += ["", "**Các bước đã chạy:** " + " · ".join(steps) + "."]
    for warning in metadata["warnings"]:
        if "paper outline" in warning or "quadrilateral" in warning:
            warning = "không tìm thấy rõ đường bao tờ giấy nên giữ nguyên khung ảnh"
        lines.append(f"- ⚠️ **Lưu ý:** {warning}.")
    return "\n".join(lines)


def build_demo(device="cpu"):
    def restore(path, mode, style, denoiser, deskew_method, make_pdf, lang):
        if path is None:
            raise gr.Error("Hãy tải ảnh tài liệu lên.")
        try:
            # Giao diện cũ gửi trạng thái ô “Nhị phân hóa” tại vị trí của kiểu ảnh.
            if isinstance(style, bool):
                style = "sauvola" if style else "magic-color"
            restorer = DocRestorer(mode, device, scan_style=style,
                                  max_size=1800 if mode == "classical" else 2600,
                                  denoise_method=denoiser, deskew_method=deskew_method)
            result = restorer.restore(load_image(path))
            pdf = None
            run_dir = Path(tempfile.mkdtemp(prefix="docrestore_demo_"))
            png = run_dir / "restored.png"
            write_rgb(png, result["image"])
            if make_pdf:
                from src.ocr import searchable_pdf
                pdf = str(searchable_pdf(result["image"], run_dir/"searchable.pdf", lang))
            gallery = [(image, STEP_NAMES.get(name, name)) for name, image in result["intermediates"].items()]
            return result["image"], gallery, describe(result["metadata"]), str(png), pdf
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="Khôi phục ảnh tài liệu") as demo:
        gr.Markdown("# Khôi phục ảnh tài liệu\nNắn phối cảnh, chỉnh nghiêng, giảm cong, khử bóng, nhiễu và mờ. "
                    "Chế độ **Tự động** tự chẩn đoán ảnh và chọn các bước phù hợp.")
        with gr.Row():
            image = gr.Image(type="filepath", label="Ảnh chụp tài liệu")
            output = gr.Image(type="numpy", label="Ảnh sau xử lý")
        with gr.Row():
            mode = gr.Dropdown([("Tự động (khuyên dùng)", "auto"), ("Quét tài liệu màu", "scan"), ("Cổ điển", "classical")],
                               value="auto", label="Phương pháp")
            denoiser = gr.Dropdown(["mean", "gaussian", "median", "bilateral", "nlm", "wiener"], value="bilateral",
                                   label="Khử nhiễu (chỉ chế độ Cổ điển)")
            skew = gr.Dropdown(["hough", "projection", "min_area_rect"], value="hough",
                               label="Chỉnh nghiêng (chỉ chế độ Cổ điển)")
        with gr.Row():
            style = gr.Dropdown([("Giữ màu (Magic Color)", "magic-color"), ("Đen trắng mềm", "soft-bw"),
                                 ("Nhị phân Sauvola", "sauvola")], value="magic-color", label="Kiểu ảnh xuất",
                                allow_custom_value=True)
            make_pdf = gr.Checkbox(value=False, label="Xuất thêm PDF")
            lang = gr.Dropdown(["vie+eng", "eng", "vie"], value="vie+eng", label="Ngôn ngữ lớp chữ trong PDF")
        button = gr.Button("Khôi phục", variant="primary")
        gallery = gr.Gallery(label="Các bước xử lý", columns=3)
        gr.Markdown("### Chẩn đoán và thời gian xử lý")
        report = gr.Markdown()
        with gr.Row():
            download = gr.File(label="Tải ảnh PNG")
            pdf = gr.File(label="Tải PDF")
        button.click(restore, [image, mode, style, denoiser, skew, make_pdf, lang],
                     [output, gallery, report, download, pdf])
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_demo(args.device).queue().launch(
        server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
