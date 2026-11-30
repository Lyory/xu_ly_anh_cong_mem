import cv2
import numpy as np
from src.classical.filters import dilate
from src.classical.frequency import homomorphic_filter


def estimate_background(img, kernel_size=None, kernel_ratio=.035, dilate_size=5):
    """Ước lượng nền giấy: giãn nở để xóa nét mực rồi lọc trung vị nhân lớn."""
    h, w = img.shape[:2]
    size = kernel_size or max(7, int(min(h, w) * kernel_ratio) | 1)
    size = max(3, min(size | 1, (min(h, w) - 1) | 1))
    # Trung vị nhân lớn (~45 px) dùng OpenCV vì cài bằng numpy quá chậm.
    return cv2.medianBlur(dilate(img, (dilate_size, dilate_size)), size)


def divide_by_background(img, kernel_ratio=.035, dilate_size=5):
    """Khử bóng bằng cách chia ảnh cho nền ước lượng: R ≈ I / L."""
    background = estimate_background(img, kernel_ratio=kernel_ratio, dilate_size=dilate_size).astype(np.float32)
    return np.clip(img.astype(np.float32) / np.maximum(background, 8) * 255, 0, 255).astype(np.uint8)


def frequency_shadow_removal(img, levels=1, kernel_ratio=.08, dilate_size=3, paper_percentile=80):
    """Khử bóng theo tần số, dựa trên ý tưởng FSENet (Li và cs., ICCV 2023) nhưng không cần học.

    Tháp Laplacian tách ảnh thành dải thấp (chiếu sáng, màu giấy) và các dải cao (nét chữ).
    Nền giấy B chỉ ước lượng trên dải thấp ở độ phân giải 1/2^levels nên nhanh hơn với ảnh lớn.
    Màu giấy đích P là phân vị `paper_percentile` của B, tức màu giấy ở vùng được chiếu sáng.
    Cách này giữ màu và độ sáng giấy thật thay vì ép nền về 255 như `divide`.
    Mỗi dải nhân hệ số g = P / B (nội suy theo kích thước dải) rồi ghép lại.
    levels=0 tương đương `divide` có màu giấy đích.
    Giá trị mặc định là tham số dò trên OSR (scripts/tune_shadow.py).
    """
    gauss = [img.astype(np.float32)]
    for _ in range(levels):
        gauss.append(cv2.pyrDown(gauss[-1]))
    low = np.clip(gauss[-1], 0, 255).astype(np.uint8)
    background = estimate_background(low, kernel_ratio=kernel_ratio, dilate_size=dilate_size).astype(np.float32)
    paper = np.percentile(background.reshape(-1, 3), paper_percentile, axis=0)
    gain = paper / np.maximum(background, 8)
    output = gauss[-1] * gain
    for level in reversed(range(levels)):
        size = gauss[level].shape[1::-1]
        band = gauss[level] - cv2.pyrUp(gauss[level + 1], dstsize=size)
        output = cv2.pyrUp(output, dstsize=size) + band * cv2.resize(gain, size, interpolation=cv2.INTER_LINEAR)
    return np.clip(output, 0, 255).astype(np.uint8)


def homomorphic_shadow_removal(img, cutoff=.025, percentile=90):
    """Khử bóng bằng lọc đồng hình trên kênh sáng L của ảnh Lab."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = homomorphic_filter(lab[..., 0], cutoff, percentile)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def remove_shadow(img, method="divide", **params):
    """Chọn phương pháp khử bóng theo tên; params chuyển tiếp tham số của phương pháp."""
    if method == "divide":
        return divide_by_background(img, **params)
    if method == "homomorphic":
        return homomorphic_shadow_removal(img, **params)
    if method == "frequency":
        return frequency_shadow_removal(img, **params)
    raise ValueError(f"Unknown shadow method: {method}")
