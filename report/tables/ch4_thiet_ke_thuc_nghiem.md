# Tư liệu chương 4: thiết kế thực nghiệm

## 4.1 Bộ dữ liệu và vai trò

Nguyên tắc: **phân tích đặc trưng và dò tham số chỉ trên tập tune; tập test chỉ chạy một lần**.
Ngoại lệ được ghi rõ: DocUNet được dùng để *mô tả* đặc trưng hình học ở chương 2 (không dò tham số nào trên đó).

| Vai trò | Tập | Số ảnh | GT | Nguồn / cách tạo | Dùng ở |
|---|---|---:|---|---|---|
| Phân tích + dò tham số | OSR (`data/tune/shadow_osr`) | 237 cặp | căn pixel | Ảnh bóng thật / GT không bóng | Ch.2 (thống kê), dò tham số khử bóng (`tune_shadow.py`), dò ngưỡng Auto (`tune_auto.py`), khảo sát độ nhạy (5.6) |
| Phân tích + dò tham số | OSR GT + suy giảm tổng hợp | 237 × 8 loại | căn pixel | Đúng các hàm của `make_test_sets.py` áp lên GT OSR | Ch.2.4–2.5, ngưỡng chẩn đoán, độ nhạy Wiener/bilateral |
| Dò tham số v2 | `data/tune/osr_synth`: OSR GT + 6 loại × 3 mức + bóng + kết hợp | 237 × 21 tập | căn pixel | `make_test_sets.py --root data/tune/osr_synth --seed 1` | Ngưỡng Auto v2, bilateral thích nghi, K Wiener, bỏ làm nét nhẹ ([v2/cai_tien_v2.md](v2/cai_tien_v2.md)) |
| Dò thiết kế hình học v2 | DocUNet tài liệu 1–32 | 64 ảnh | scan phẳng | nửa đầu DocUNet | Chọn cách gọi UVDoc; nửa 33–65 giữ lại để kiểm chứng |
| Test (tổng hợp, theo mức độ) | `data/test/<loại>_light`, `<loại>_heavy` | 87 × 12 | căn pixel | nhiễu σ 5/30; muối tiêu 1/5 %; JPEG Q 50/10; Gaussian σ 1/2,5; chuyển động 5/15 px; mất nét r 2/5 (mức vừa = tập gốc); seed 0 | Bảng theo mức độ (v2) |
| Test (tổng hợp, 1 suy giảm) | Jung GT + suy giảm (`data/test/<loại>`) | 87 × 7 | căn pixel | gaussian_noise σ=15; salt_pepper 2 %; jpeg Q=30; gaussian_blur σ=1,5; motion_blur 9 px góc ngẫu nhiên; defocus_blur r=3; shadow_synthetic; seed 0 | 5.3, 5.4 |
| Test (tổng hợp, kết hợp) | `data/test/combined` | 87 | căn pixel | bóng (`add_shadow`) → 1 loại mờ ngẫu nhiên (34 Gaussian, 27 chuyển động, 26 mất nét) → nhiễu σ=10; seed 0 | 5.4, 5.6 (ablation) |
| Test (tổng hợp, cong) | `data/test/warp` | 87 | bmap | `add_warp` strength 0,07 | 5.1 (warp sweep), hình ch.2/3 |
| Test (thật, bóng) | Jung ACCV 2018 (`shadow_jung`) | 87 | căn pixel | supplementary Water-Filling | 5.2 |
| Test (thật, bóng, chéo tập) | RDD CVPR 2023 test (`shadow_rdd`) | 545 | căn pixel | Google Drive của RDD | 5.2 |
| Test (thật, cong/gấp/vò) | DocUNet CVPR 2018 (`warp_docunet`) | 130 ảnh / 65 scan | scan phẳng (không căn pixel) | DocUNet benchmark | 5.1, 5.5 (OCR), 5.7 (thời gian) |
| Minh họa | 3 ảnh test (DocUNet 1_1, Jung rect_4 mờ, rect_34 nhiễu) | 3 | – | chọn để có đủ cong/bóng/mờ/nhiễu | Hình demo (`report/figures/demo`) |

Ghi chú: các tập tổng hợp lấy chung 87 tài liệu GT của Jung, nên cùng nội dung với `shadow_jung`; chúng đo loại
suy giảm khác nhau nên không làm lộ kết quả, nhưng không phải tài liệu độc lập. Ảnh Jung lộn ngược sẵn trong bộ
dữ liệu; chỉ xoay 180° khi vẽ hình minh họa.

## 4.2 Chỉ số đánh giá

| Chỉ số | Định nghĩa | Dùng khi |
|---|---|---|
| PSNR | 10·log10(255²/MSE), RGB uint8 nguyên kích thước (như `SCRIPT_PSNR.m` của Jung) | GT căn pixel |
| PSNR* | PSNR sau bù sáng toàn cục: nhân mỗi kênh để trung bình bằng GT (`tune_shadow.gain_compensate`) | Khi phương pháp làm trắng giấy còn GT có giấy xám (Jung ~220, OSR ~185) |
| SSIM | Cửa sổ Gaussian σ=1,5 (`src/metrics.py`) | GT căn pixel |
| RMSE | thang 0–255 | bảng khử bóng kiểu FSENet |
| MS-SSIM, LD, AD | `evalScript.m` của UVDoc chạy bằng Octave (SIFT-flow) | DocUNet |
| Độ cong dòng chữ | độ lệch trung vị của dòng so với đường thẳng (px @ rộng 1000), `text_line_curvature` | DocUNet, kiểm chứng đặc trưng |
| shadow_score | (P90 − P10)/P90 của nền ước lượng | kiểm chứng độ đều chiếu sáng |
| F1 biên | F1 giữa biên Canny(50,150) của ảnh ra và GT, dung sai 1 px | bảo toàn biên khi khử nhiễu |
| σ nhiễu còn lại | ước lượng Immerkær trên ảnh ra | khử nhiễu |
| Độ sắc biên | \|Laplacian\|/\|gradient\| trên 1 % biên mạnh nhất | khử mờ |
| Balanced accuracy | trung bình độ nhạy và độ đặc hiệu của từng quyết định | chẩn đoán Auto |
| CER, WER | `jiwer`, sau khi gộp khoảng trắng | OCR |

## 4.3 Đối chứng và giao thức

- Đối chứng nội bộ: ảnh vào; 3 chế độ (Cổ điển, Quét, Tự động); từng thuật toán thay thế (6 bộ lọc nhiễu; unsharp /
  Wiener với 3 loại PSF / Richardson–Lucy; divide / homomorphic / frequency / whiten_paper); UVDoc pretrained.
- Đối chứng đã công bố: output gốc của tác giả cho Bako, Kligler, Water-Filling, rolling ball… trên Jung; số
  UVDoc công bố trên DocUNet (đo lại bằng cùng pipeline Octave).
- Tập có GT căn pixel: tắt phối cảnh và chỉnh nghiêng (`modules={"perspective": False, "deskew": False}`) để
  giữ tọa độ; `max_size=None` (không thu nhỏ).
- DocUNet (thật, không căn pixel): chạy đầy đủ từng chế độ với giới hạn cạnh dài như `scan.py`
  (classical 1800 px, scan/auto 2600 px).
- OCR: Tesseract 5.3.4, `eng`, `--psm 3`; văn bản chuẩn = OCR bản scan phẳng (giao thức DewarpNet/DocTr), báo
  cả tập con nhiều chữ (≥ 150 từ trong văn bản chuẩn).
- Thời gian: một tiến trình, tuần tự, cùng máy; tách theo từng bước từ `metadata["timings"]`.
- Không dò tham số trên `data/test/`. Ngưỡng Auto và tham số khử bóng chỉ dò trên OSR.

## 4.4a Môi trường thực nghiệm

| Mục | Giá trị |
|---|---|
| CPU | Intel Core i5-1240P (12 nhân / 16 luồng), không dùng GPU |
| RAM | 15 GiB |
| Hệ điều hành | Linux 7.0 |
| Python | 3.12.3 |
| Thư viện | OpenCV 4.14.0, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, PyTorch 2.15.0+cpu (chỉ cho UVDoc) |
| OCR | Tesseract 5.3.4 (`eng`, `vie`) qua pytesseract 0.3.13; jiwer 4.0.0 |
| UVDoc | trọng số pretrained `external/UVDoc/model/best_model.pkl` (không huấn luyện lại) |

## 4.4b Thiết lập tham số (lấy từ mã nguồn)

| Bước | Tham số | Nguồn |
|---|---|---|
| Tiền xử lý | cạnh dài ≤ 1800 px (classical) / 2600 px (scan, auto); ảnh phân tích chẩn đoán ≤ 1000 px | `scripts/restore.py`, `src/diagnose.py` |
| Tìm tứ giác | Canny trễ 40/120; đóng hình thái 5×5; approxPolyDP ε = 0,02·chu vi; diện tích ≥ 20 % ảnh; loại tứ giác nếu bên ngoài không tối hơn bên trong quá 25 mức | `detect_document.py` |
| Tách giấy | ảnh 640 px; ngưỡng sáng theo hàng 0,72·P25; GrabCut 3 vòng; đóng 31×31; nhận nếu phủ 23–98 % và chứa tâm; 4 góc chiếm ≥ 55 % diện tích đường bao | `paper_segmentation.py`, `scan.py` |
| Nắn lưới | nội suy tuyến tính 2 cặp mép đối diện; rơi về homography khi định thức Jacobi ≤ 0 | `scan.py` |
| UVDoc | chỉ nhận khi đường kẻ còn phát hiện được, hoặc độ cong dòng chữ sau ≤ 0,8 × trước và lượng mực ≥ 0,8 × trước (cần ≥ 20 cặp dải có chữ) | `scan.py` |
| Chỉnh nghiêng | HoughLinesP (ρ=1, θ=0,25°, ngưỡng 30, dài ≥ W/8, khe 15); trung vị góc, giới hạn ±12°; chỉ xoay khi > 0,15° | `deskew.py` |
| Nắn dòng chữ | ngưỡng thích nghi Gaussian 31 (offset 12); đóng ngang (3, W/35); dòng ≥ 30 % chiều rộng; đa thức bậc 2 | `dewarp_classic.py` |
| Khử bóng divide | nền = trung vị (3,5 % cạnh ngắn) sau giãn nở 5×5; R = I/B | `shadow_removal.py` |
| Khử bóng frequency | L = 1 mức tháp; nhân 8 %; giãn nở 3×3; màu giấy đích P80 (dò trên OSR) | `shadow_removal.py` |
| Homomorphic | D₀ = 0,025, P90 (mặc định); D₀ = 0,005, P99 (dò trên OSR) | `shadow_removal.py`, `configs/shadow_benchmark.yaml` |
| Làm trắng giấy | ảnh 640 px; đóng elip 2,6 % cạnh ngắn + Gaussian; sàn nền 40 % màu giấy; ánh xạ 1 − (0,963 − I/B)·1,45 | `scan.py` |
| Khử nhiễu | v2: bilateral d=9, σ_color = 2,5·1,45·σ̂ (tối thiểu 5), σ_space=5 (v1: d=5, σ_color=25, σ_space=3); trung vị 3×3 | `denoise.py`, `diagnose.py` |
| Làm nét | unsharp a=0,6 (classical), a=0,28 (scan); auto v2 không làm nét khi không phát hiện mờ (v1: a=0,28) | `pipeline.py`, `deblur.py` |
| Wiener (Auto) | PSF chuyển động (L, θ từ cepstrum) K=0,01; đĩa r=(đáy+1)/2 K=0,01; Gaussian σ=1,5 K=0,02 (v2: chỉ khi độ sắc < 0,028); ảnh có nhiễu: K=0,1 | `diagnose.py` |
| Ngưỡng Auto | v2: σ̂ > 3,3; điểm xung > 0,6 %; spot cepstrum > 3,0 (có nhiễu > 2,9); độ sắc biên < 0,058 (có nhiễu, đo sau NLM: < 0,056); đáy vòng ≥ 5 px và độ sâu vòng > 3,35. v1: σ̂ > 6,7; xung > 1,1 %; spot > 3,6; độ sắc < 0,042 | `diagnose.py` (dò trên `data/tune/osr_synth`, `report/tables/auto_thresholds.csv`) |
| Tương phản / nhị phân | CLAHE clip 2, lưới 8×8; Sauvola cửa sổ 31, k=0,2 (kiểu xuất: cửa sổ max(35, 4 % cạnh ngắn), k=0,16, ngưỡng ≤ 222) | `binarize.py` |
| OCR | Tesseract `--psm 6` (mặc định ứng dụng), `--psm 3` khi đánh giá toàn trang | `src/ocr.py`, `report_experiments.py` |
