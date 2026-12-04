from pathlib import Path
import time
from src.classical.preprocess import preprocess, load_image
from src.classical.detect_document import detect_document, rectify_document
from src.classical.dewarp_classic import dewarp_classic
from src.classical.deskew import deskew
from src.classical.shadow_removal import remove_shadow
from src.classical.scan import dewarp_unsegmented, rectify_paper, whiten_paper
from src.classical.denoise import denoise
from src.classical.deblur import deblur, disk_psf, gaussian_psf, unsharp_mask
from src.classical.frequency import motion_psf
from src.classical.binarize import SCAN_STYLES, clahe, render_scan_style, sauvola_threshold
from src.diagnose import _analysis_gray, auto_plan, bilateral_params, diagnose, noise_sigma, select_modules
from src.utils import validate_rgb

DEFAULT_ORDER = ("perspective", "deskew", "dewarp", "shadow", "denoise", "deblur", "contrast", "binarize")
# Chế độ auto khử nhiễu trước khi làm trắng giấy, vì làm trắng kéo giãn tương phản và khuếch đại nhiễu.
# Giải chập cũng chạy trước làm trắng giấy, vì mờ xảy ra trên ảnh chụp gốc (tuyến tính) chứ không phải ảnh đã kéo tương phản.
AUTO_ORDER = ("perspective", "deskew", "dewarp", "denoise", "deblur", "shadow", "contrast", "binarize")
LOCAL_UVDOC = Path(__file__).resolve().parents[1] / "external" / "UVDoc"


def _scan_dewarper(device):
    """Tạo hàm nắn UVDoc khi tìm thấy mã mô hình và trọng số cục bộ."""
    checkpoint = LOCAL_UVDOC / "model" / "best_model.pkl"
    if not ((LOCAL_UVDOC / "model.py").is_file() and checkpoint.is_file()):
        return None

    wrapper = None

    def dewarp(image):
        """Nạp UVDoc ở lần gọi đầu và trả ảnh đã nắn cùng lưới lấy mẫu ngược."""
        nonlocal wrapper
        if wrapper is None:
            from src.models.pretrained_wrappers import UVDocWrapper
            wrapper = UVDocWrapper(LOCAL_UVDOC, checkpoint, device)
        return wrapper(image), wrapper.last_bmap

    return dewarp


def _apply_sharpen(img, spec):
    """Làm nét theo kế hoạch của chế độ auto: unsharp, hoặc giải chập Wiener với PSF đĩa / Gaussian."""
    if spec["method"] == "unsharp":
        return unsharp_mask(img, spec["amount"], spec["sigma"])
    if spec["psf"] == "disk":
        psf = disk_psf(spec["radius"])
    elif spec["psf"] == "motion":
        psf = motion_psf(spec["length"], spec["angle"])
    else:
        psf = gaussian_psf(int(6 * spec["sigma"]) | 1, spec["sigma"])
    return deblur(img, "wiener", psf=psf, balance=spec["balance"])


class DocRestorer:
    """Điều phối các bước phục hồi theo chế độ: tự động (auto), quét màu (scan) hoặc cổ điển (classical)."""
    def __init__(self, mode="classical", device="cpu", modules=None, order=None, adaptive=False, max_size=1800,
                 white_balance=False, edge_method="canny", deskew_method="hough",
                 shadow_method="divide", denoise_method="bilateral", deblur_method="unsharp",
                 estimate_psf=False, dewarp_backend=None, scan_style=None, shadow_params=None):
        """Chọn thứ tự xử lý và các bước bật cho chế độ phục hồi.

        dewarp_backend: hàm nắn pretrained tùy chọn (UVDoc) thay cho dewarp cổ điển, dùng để đối chứng.
        Chế độ scan và auto tự dùng UVDoc cục bộ trong external/UVDoc nếu có trọng số.
        Chế độ auto chạy như scan, nhưng tự quyết khử nhiễu, mức làm nét và chỉnh nghiêng theo chẩn đoán ảnh.
        """
        if mode not in {"classical", "scan", "auto"}:
            raise ValueError(f"Unknown mode: {mode}")
        if scan_style is not None and scan_style not in SCAN_STYLES:
            raise ValueError(f"Unknown scan style: {scan_style}")
        self.scan_style = scan_style
        self.shadow_params = shadow_params or {}
        self.mode, self.device = mode, device
        self.adaptive, self.max_size, self.white_balance = adaptive, max_size, white_balance
        self.edge_method, self.deskew_method = edge_method, deskew_method
        self.shadow_method, self.denoise_method, self.deblur_method = shadow_method, denoise_method, deblur_method
        self.estimate_psf, self.dewarp_backend = estimate_psf, dewarp_backend
        self.modules = dict.fromkeys(DEFAULT_ORDER, True)
        self.modules.update({"binarize": False, "contrast": False})
        if mode == "scan":
            self.modules.update({"deskew": False, "dewarp": False, "denoise": False})
        if mode == "auto":
            self.modules.update({"dewarp": False})
        if modules:
            if set(modules)-set(DEFAULT_ORDER):
                raise ValueError(f"Unknown modules: {set(modules)-set(DEFAULT_ORDER)}")
            self.modules.update(modules)
        self.order = tuple(order or (AUTO_ORDER if mode == "auto" else DEFAULT_ORDER))
        if len(set(self.order)) != len(self.order) or set(self.order) != set(DEFAULT_ORDER):
            raise ValueError("order must be a permutation of all pipeline stages")

    def restore(self, img):
        """Nhận đường dẫn hoặc ảnh RGB, trả ảnh cuối, ảnh trung gian và thông số xử lý."""
        started = time.perf_counter()
        if isinstance(img, (str, Path)):
            img = load_image(img)
        validate_rgb(img)
        current = preprocess(img, self.max_size, self.white_balance)
        enabled = self.modules.copy()
        scores = None
        if self.adaptive:
            # diagnose() tốn gần nửa thời gian xử lý (dò dòng chữ) nên chỉ chạy khi cần chọn module.
            scores = diagnose(current)
            selected = select_modules(scores)
            for name in ("shadow", "deblur", "dewarp"):
                enabled[name] = enabled[name] and selected[name]
        plan = None
        if self.mode == "auto":
            plan = auto_plan(current)
            enabled["denoise"] = enabled["denoise"] and plan["denoise"] is not None
            enabled["deblur"] = enabled["deblur"] and plan["sharpen"] is not None
        intermediates = {"input": img.copy(), "preprocess": current.copy()}
        metadata = {"mode": self.mode, "enabled": enabled,
                    "order": list(self.order), "warnings": [], "timings": {}}
        if scores is not None:
            metadata["scores"] = scores
        if plan is not None:
            metadata["auto"] = plan
        scan_like = self.mode in {"scan", "auto"}
        style = self.scan_style
        if scan_like and style is None:
            style = "sauvola" if enabled["binarize"] else "magic-color"
        bmap = None
        for stage in self.order:
            if not enabled[stage]:
                continue
            if self.mode == "auto" and stage == "deskew" and "paper_geometry" in metadata:
                continue  # Đã nắn theo mép giấy nên không cần chỉnh nghiêng thêm.
            tick = time.perf_counter()
            if stage == "perspective":
                if scan_like:
                    if not hasattr(self, "_dewarper"):
                        # Tạo một lần cho mỗi DocRestorer: v1 tạo lại ở mỗi ảnh nên nạp lại trọng số UVDoc mỗi lần.
                        self._dewarper = _scan_dewarper(self.device)
                    dewarper = self._dewarper
                    page, geometry = rectify_paper(current, dewarper)
                    if page is None and dewarper is not None:
                        # Không tách được tờ giấy (thường do ảnh đã cắt sát mép): thử UVDoc trên cả ảnh.
                        page, fallback = dewarp_unsegmented(current, dewarper)
                        geometry = {**fallback, "text_dewarper": "uvdoc"} if page is not None else None
                    corners = None if page is not None or self.mode == "scan" else detect_document(current)
                    if page is not None:
                        current = page
                        metadata["paper_geometry"] = geometry
                    elif corners is not None:
                        # Auto: không tách được tờ giấy (ảnh đã cắt sát, nền sáng) thì thử tứ giác Canny.
                        current, matrix = rectify_document(current, corners)
                        metadata["perspective_matrix"] = matrix.tolist()
                    else:
                        metadata["warnings"].append("No confident paper outline; crop skipped")
                else:
                    corners = detect_document(current, edge_method=self.edge_method)
                    if corners is not None:
                        current, matrix = rectify_document(current, corners)
                        metadata["perspective_matrix"] = matrix.tolist()
                    else:
                        # Ảnh chụp thật có nền rối, trang cong: tách vùng giấy (ngưỡng sáng + GrabCut)
                        # rồi nắn theo đường bao. Không truyền UVDoc để bước này vẫn thuần cổ điển.
                        page, geometry = rectify_paper(current, None)
                        if page is not None:
                            current = page
                            metadata["paper_geometry"] = geometry
                        else:
                            metadata["warnings"].append("No confident document quadrilateral; perspective skipped")
            elif stage == "deskew":
                current, metadata["deskew_angle"] = deskew(current, self.deskew_method)
            elif stage == "dewarp":
                if self.dewarp_backend:
                    current = self.dewarp_backend(current)
                    bmap = getattr(self.dewarp_backend, "last_bmap", None)
                else:
                    current, bmap = dewarp_classic(current, return_map=True)
            elif stage == "shadow":
                if scan_like:
                    table = metadata.get("paper_geometry", {}).get("table_rectification", {})
                    current = whiten_paper(current, table.get("table_lower_edge"))
                else:
                    current = remove_shadow(current, self.shadow_method, **self.shadow_params)
            elif stage == "denoise":
                if plan:
                    current = denoise(current, plan["denoise"], **plan["denoise_params"])
                elif self.denoise_method == "bilateral":
                    # σ_color theo mức nhiễu ước lượng: ảnh sạch gần như không bị lọc, ảnh nhiễu nặng được lọc mạnh.
                    current = denoise(current, "bilateral", **bilateral_params(noise_sigma(_analysis_gray(current))))
                else:
                    current = denoise(current, self.denoise_method)
            elif stage == "deblur":
                psf = None
                if self.estimate_psf and self.deblur_method != "unsharp":
                    from src.classical.frequency import estimate_motion_psf
                    psf, metadata["psf"] = estimate_motion_psf(current)
                if plan is not None:
                    current = _apply_sharpen(current, plan["sharpen"])
                elif self.mode == "scan" and self.deblur_method == "unsharp":
                    current = unsharp_mask(current, amount=.28)
                else:
                    current = deblur(current, self.deblur_method, psf=psf)
            elif stage == "contrast":
                current = clahe(current)
            elif stage == "binarize":
                if style is not None:
                    continue
                # Light median filtering suppresses isolated threshold artifacts.
                current = sauvola_threshold(denoise(current, "median"))
            validate_rgb(current)
            intermediates[stage] = current.copy()
            metadata["timings"][stage] = time.perf_counter()-tick
        if style is not None:
            tick = time.perf_counter()
            geometry = metadata.get("paper_geometry")
            # Ảnh UVDoc đã làm trắng phần ngoài mặt nạ giấy; dọn mép thêm sẽ xóa nhầm chữ sát lề.
            clean_edges = bool(geometry) and "text_dewarper" not in geometry
            current = render_scan_style(current, style, clean_edges=clean_edges)
            intermediates["scan_style"] = current.copy()
            metadata["scan_style"] = style
            metadata["timings"]["scan_style"] = time.perf_counter()-tick
        metadata["elapsed_seconds"] = time.perf_counter()-started
        return {"image": current, "intermediates": intermediates, "metadata": metadata, "bmap": bmap}
