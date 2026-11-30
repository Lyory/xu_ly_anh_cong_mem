"""Adapter UVDoc chính thức; trọng số do người dùng cung cấp."""
import importlib.util
from pathlib import Path
import cv2
import numpy as np


class UVDocWrapper:
    """Nạp UVDoc đã huấn luyện và nắn trang ở độ phân giải của ảnh đầu vào."""

    def __init__(self, repo, checkpoint, device="cpu"):
        """Khởi tạo kiến trúc gốc và nạp trọng số trên thiết bị được chọn."""
        import torch
        self.torch, self.device = torch, torch.device(device)
        source = Path(repo).resolve() / "model.py"
        spec = importlib.util.spec_from_file_location("_doc_restore_uvdoc", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.UVDocnet(num_filter=32, kernel_size=5).to(self.device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model_state"], strict=True)
        self.model.eval()

    def __call__(self, img):
        """Trả ảnh RGB đã nắn và lưu lưới tọa độ nguồn trong last_bmap."""
        torch = self.torch
        from torch.nn import functional as F
        source = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()[None].to(self.device)/255
        small = cv2.resize(img.astype(np.float32)/255, (488, 712))
        tensor = torch.from_numpy(small.transpose(2, 0, 1).copy())[None].to(self.device)
        with torch.inference_mode():
            points, _ = self.model(tensor)
            grid = F.interpolate(points, img.shape[:2], mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            # Match upstream UVDoc's zero padding exactly.
            output = F.grid_sample(source, grid, align_corners=True)
            self.last_bmap = grid[0].cpu().numpy()
        return (output[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)*255).round().astype(np.uint8)


def load_backends(config_file):
    """Đọc file YAML và khởi tạo backend nắn ảnh pretrained."""
    import yaml
    config = yaml.safe_load(Path(config_file).read_text()) or {}
    constructors = {"uvdoc": UVDocWrapper}
    result = {}
    for stage, settings in config.items():
        if stage != "dewarp_backend":
            raise ValueError(f"Unknown backend stage: {stage}")
        options = dict(settings)
        name = options.pop("name")
        result[stage] = constructors[name](**options)
    return result
