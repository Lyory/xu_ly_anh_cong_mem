# Khử bóng trên benchmark Jung et al. (ACCV 2018)

**Dữ liệu:** 87 cặp ảnh tài liệu thật (chụp điện thoại + scanner), đã nắn phẳng,
GT không bóng căn pixel. Nguồn: supplementary của bài *Water-Filling: An Efficient
Algorithm for Digitized Document Shadow Removal* (Jung, Hasan, Kim — ACCV 2018),
liên kết trong <https://github.com/seungjun45/Water-Filling>. Đặt tại
`data/public/jung/PSNR/{Original,GroundTruth}` (không commit); `data/test/shadow_jung/{input,target}`
là symlink tới hai thư mục này.

**Protocol:** giống `SCRIPT_PSNR.m` của tác giả. PSNR trên ảnh RGB uint8 nguyên
kích thước, đỉnh 255, lấy trung bình và trung vị trên 87 ảnh. Bài gốc không báo SSIM.
Cột SSIM dùng `src/metrics.py` (Gaussian σ=1.5), chỉ để tham khảo nội bộ.

**Kiểm chứng protocol:** chạy `scripts/evaluate.py` trên ảnh gốc và trên output có
sẵn của 6 baseline trong supplementary. Mọi giá trị PSNR khớp
`mse_and_psnr_data_results.txt` của tác giả đến 4 chữ số thập phân.

**Không tinh chỉnh trên tập này:** bộ dữ liệu không có tập train/val, nên mọi lần
chỉnh tham số theo kết quả ở đây đều là tinh chỉnh trên tập test. Hàng `*_osr_tuned`
dùng tham số dò trên một tập khác (OSR, xem mục cuối) rồi chạy trên Jung đúng một lần.

## Kết quả

| Phương pháp | PSNR TB | PSNR trung vị | SSIM | Nguồn số |
|---|---:|---:|---:|---|
| Ảnh gốc (không xử lý) | 14.87 | 15.10 | 0.879 | đo lại, khớp bài báo |
| Bako et al. (ACCV 2016) | 14.62 | 13.91 | 0.860 | output của tác giả |
| Tableau | 14.16 | 15.23 | 0.763 | output của tác giả |
| Kligler et al. (CVPR 2018) | 19.04 | 19.13 | 0.826 | output của tác giả |
| ImageJ rolling ball r=25 | 20.30 | 20.63 | 0.906 | output của tác giả |
| ImageJ rolling ball r=50 | 20.76 | 21.13 | 0.907 | output của tác giả |
| Inpainting | 20.14 | 21.14 | 0.883 | output của tác giả |
| Water-Filling (Jung, ACCV 2018) | **23.38** | **23.45** | 0.902 | output của tác giả |
| **Project:** `shadow_divide` | 17.94 | 18.39 | 0.870 | đo trên project |
| **Project:** `shadow_homomorphic` | 19.96 | 21.11 | 0.862 | đo trên project |
| **Project:** `shadow_divide_osr_tuned` | 17.33 | 17.68 | 0.874 | tham số dò trên OSR |
| **Project:** `shadow_homomorphic_osr_tuned` | 19.61 | 19.94 | 0.879 | tham số dò trên OSR |
| **Project:** `classical_full` (bóng + khử nhiễu + làm nét) | 17.35 | 17.87 | 0.852 | đo trên project |
| **Project:** `scan_magic_color` | 16.13 | 16.50 | 0.821 | đo trên project |

## Nhận xét

- Phương pháp tốt nhất của project là `shadow_homomorphic`, đạt 19.96 dB. Kết quả
  này hơn Kligler (CVPR 2018), Bako và Tableau, ngang Inpainting và rolling ball,
  nhưng kém Water-Filling khoảng 3.4 dB.
- Mặc định `divide` của pipeline kém `homomorphic` khoảng 2 dB trên tập này.
- Thêm khử nhiễu + làm nét (`classical_full`) làm PSNR giảm 0.6 dB so với chỉ khử bóng.
  GT là ảnh scan không làm nét, nên unsharp bị tính là sai lệch.
- Mọi phương pháp của project đều có SSIM thấp hơn ảnh gốc: PSNR tăng nhờ nền sáng
  đều, nhưng cấu trúc cục bộ quanh nét chữ bị biến đổi.
- `scan_magic_color` hướng tới ảnh "đẹp" (nền trắng tuyệt đối, chữ đậm) chứ không
  bám GT. PSNR thấp không có nghĩa là ảnh khó đọc.

## Tái lập

```bash
J=data/public/jung/PSNR
python -m scripts.evaluate --input $J/Original --target $J/GroundTruth \
  --configs configs/jung_shadow.yaml --output report/tables/jung_shadow.csv
# Baseline: chạy cấu hình chỉ có `- name: input` với --input $J/<thư mục baseline>
```

`jung_shadow.csv` / `_summary.csv` chứa kết quả từng ảnh và trung bình của project.
`jung_shadow_baselines.csv` chứa kết quả từng ảnh của baseline. OpenCV và MATLAB có
thể giải mã JPEG khác nhau rất ít, nhưng ở đây số liệu vẫn khớp đến 4 chữ số.

## Dò tham số trên OSR rồi kiểm tra trên Jung

**Tập dò:** OSR (*Optical Shadow Removal*, Wang & Chen, Sensors 2020), phần
Control: 237 cặp ảnh 960×544 thuộc 23 tài liệu, tải từ
<https://github.com/BingshuCV/DocumentShadowRemoval> (AGPL-3.0). Đặt tại
`data/tune/shadow_osr/{input,target}`. Ban đầu dự định dùng tập Kligler (CVPR 2018),
nhưng bản Kaggle đã bị gỡ (404) và chỉ còn bản trên Baidu Pan.

**Tiêu chí dò:** GT của OSR có nền giấy xám (trung vị ≈ 184), còn output của project
làm trắng nền (≈ 250). PSNR thô vì vậy chủ yếu đo độ phơi sáng của bộ dữ liệu: mọi
cấu hình đều có PSNR thô thấp hơn ảnh gốc (17.1 dB). Vì thế chọn tham số theo **PSNR
sau bù độ sáng**: nhân mỗi kênh output với một hệ số để trung bình bằng GT, rồi mới
tính PSNR. Chỉ số này chỉ phạt độ sáng không đều và sai lệch quanh nét chữ. Hệ số
lấy từ GT, nên đây là chỉ số chẩn đoán chứ không phải output thật của phương pháp.

**Lưới và kết quả trên OSR** (`report/tables/osr_shadow_tuning.csv`, `scripts/tune_shadow.py`):

| Phương pháp | Lưới | Mặc định → tốt nhất | PSNR bù sáng trên OSR |
|---|---|---|---:|
| divide | kernel_ratio ∈ {.02….18}, dilate_size ∈ {3…21} | (.035, 5) → (.05, 3) | 24.31 → 24.63 |
| homomorphic | cutoff ∈ {.005….1}, percentile ∈ {80…99} | (.025, 90) → (.005, 99) | 21.48 → 23.02 |

Với homomorphic, giá trị tốt nhất nằm ở biên lưới (cutoff nhỏ nhất, percentile lớn nhất).

**Kiểm tra trên Jung** (`report/tables/jung_shadow_gain_comp.csv`):

| Phương pháp | PSNR thô | PSNR bù sáng TB | PSNR bù sáng trung vị |
|---|---:|---:|---:|
| Ảnh gốc | 14.87 | 19.93 | 20.01 |
| Kligler et al. | 19.04 | 20.04 | 20.12 |
| Inpainting | 20.14 | 21.67 | 22.58 |
| Bako et al. | 14.62 | 22.90 | 23.14 |
| ImageJ rolling ball r=50 | 20.76 | 23.87 | 24.07 |
| Water-Filling | 23.38 | **24.33** | **24.38** |
| `shadow_divide` (mặc định) | 17.94 | 22.34 | 23.13 |
| `shadow_homomorphic` (mặc định) | 19.96 | 20.87 | 21.55 |
| `shadow_divide_osr_tuned` | 17.33 | 22.61 | 23.62 |
| `shadow_homomorphic_osr_tuned` | 19.61 | 22.52 | 23.33 |

**Nhận xét:**
- Tham số dò trên OSR chuyển được sang Jung khi xét phần khử bóng: PSNR bù sáng tăng
  1.65 dB với homomorphic và 0.27 dB với divide. SSIM cũng tăng (0.862 → 0.879 và 0.870 → 0.874).
- PSNR thô lại giảm nhẹ (−0.35 và −0.61 dB), vì output sau khi dò trắng hơn nền GT
  của Jung (≈ 218–233). Phần giảm này do mức sáng toàn cục, không phải do còn bóng.
- Bảng chính cho thấy homomorphic mặc định hơn divide 2 dB PSNR thô, nhưng sau khi bù
  sáng thì divide lại hơn 1.5 dB. Phần lớn lợi thế PSNR thô của homomorphic đến từ
  việc độ sáng output tình cờ gần với GT của Jung.
- Sau khi bù sáng, project còn kém Water-Filling khoảng 1.7 dB (PSNR thô kém 3.4 dB)
  và kém rolling ball khoảng 1.3 dB.
- Mặc định của pipeline chưa đổi. Muốn dùng tham số đã dò thì truyền `shadow_params`
  cho `DocRestorer` (xem `configs/jung_shadow.yaml`).

```bash
python -m scripts.tune_shadow            # dò trên data/tune/shadow_osr, ~7 phút với 16 luồng
python -m scripts.evaluate --input data/test/shadow_jung/input --target data/test/shadow_jung/target \
  --configs configs/jung_shadow.yaml --output report/tables/jung_shadow.csv
```
