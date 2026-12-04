# Doc Restore — Khôi phục ảnh tài liệu cong, bóng đổ và mờ

Project cuối kỳ môn Xử lý ảnh. Đầu vào là ảnh chụp tài liệu bằng điện thoại, đầu ra là trang
phẳng, sáng đều, rõ chữ, có thể OCR và xuất PDF. Project gồm các thuật toán xử lý ảnh cổ điển
(OpenCV/NumPy/SciPy), mô hình UVDoc pretrained hỗ trợ nắn trang trong chế độ quét, OCR Tesseract và demo
Gradio. Không có phần nào cần huấn luyện.

README gồm ba phần:

1. [Hướng dẫn chạy](#1-hướng-dẫn-chạy)
2. [Các bước thuật toán](#2-các-bước-thuật-toán)
3. [Đánh giá kết quả so với các phương pháp khác](#3-đánh-giá-kết-quả)

---

## 1. Hướng dẫn chạy

Mọi lệnh chạy từ thư mục gốc project bằng `python -m ...`.

### 1.1 Cài đặt

Cần Python 3.10 trở lên. Project đã được kiểm tra bằng Python 3.12 trên CPU.

```bash
git clone https://github.com/Lyory/xu_ly_anh_cong_mem.git
cd xu_ly_anh_cong_mem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# torch bản CPU chỉ dùng để chạy UVDoc trong chế độ quét.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

OCR cần cài Tesseract ở mức hệ thống. Không có Tesseract thì phần phục hồi ảnh vẫn chạy được.

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-vie
```

Project dùng `opencv-python-headless` để chạy được trên máy chủ hoặc Kaggle, các thuật toán giống bản có GUI.
Bản clone đã kèm trọng số [UVDoc](https://github.com/tanguymagne/UVDoc/tree/4c9b82b537057aff2526e6dd118a847cdd072e82)
tại `external/UVDoc/model/best_model.pkl`.

### 1.2 Quét một ảnh

```bash
python scan.py duong/dan/tai-lieu.jpg --style magic-color --output outputs/tai-lieu.png --pdf
```

Mặc định `scan.py` chạy chế độ **Tự động**: máy tự chẩn đoán ảnh rồi chọn các bước phù hợp (xem
[mục 2.1](#21-ba-chế-độ-dùng-những-gì)). Thêm `--mode scan` hoặc `--mode classical` nếu muốn chọn tay.
Lệnh ghi ảnh PNG (kèm các bước trung gian) và PDF cùng tên. Có ba kiểu xuất:

| `--style` | Kết quả |
|---|---|
| `magic-color` | Giữ màu mực, nền trắng sáng |
| `soft-bw` | Ảnh xám, giữ sắc độ của nét mảnh |
| `sauvola` | Ảnh nhị phân đen/trắng |

### 1.3 Demo giao diện web

```bash
python -m app.demo          # mở http://127.0.0.1:7860
```

Mặc định là **Tự động (khuyên dùng)**: chỉ cần tải ảnh lên rồi bấm **Khôi phục**. Có thể chọn tay **Quét tài
liệu màu** hoặc **Cổ điển** (khác nhau thế nào: xem [mục 2.1](#21-ba-chế-độ-dùng-những-gì)), chọn **Kiểu ảnh
xuất**, và bật **Xuất thêm PDF** nếu cần. Phần **Chẩn đoán và thời gian xử lý** giải thích bằng lời máy đã
phát hiện gì (giấy, nhiễu, mờ) và đã làm những bước nào.

### 1.4 Dòng lệnh đầy đủ

```bash
python -m scripts.restore data/real_test/page.jpg --mode auto --output outputs/page.png     # tự động
python -m scripts.restore data/real_test/page.jpg --output outputs/page.png                 # cổ điển
python -m scripts.restore data/real_test/page.jpg --mode scan --style soft-bw --pdf --lang vie+eng
# Cổ điển nhưng thay bước nắn cong bằng UVDoc (để đối chứng)
python -m scripts.restore data/real_test/page.jpg --backend-config configs/pretrained.example.yaml
```

Lệnh trên xuất ảnh, các ảnh trung gian và metadata JSON. Dùng từ Python:

```python
from src.pipeline import DocRestorer
restorer = DocRestorer(mode="classical", shadow_method="frequency",
                       modules={"contrast": True, "binarize": False})
result = restorer.restore("data/real_test/page.jpg")   # dict: image, intermediates, metadata, bmap
```

Ảnh cá nhân trong `data/real_test/` chỉ giữ trên máy người dùng và không được commit.

### 1.5 Đánh giá trên bộ dữ liệu công khai

Dữ liệu test đặt tại `data/test/<loại>/{input,target}`, tập dò tham số đặt tại `data/tune/`.
Cách tải từng tập ghi trong [data/test/README.md](data/test/README.md).

```bash
# Khử bóng: dò tham số trên OSR, rồi kiểm tra chéo trên Jung / RDD / Kligler chưa từng thấy
python -m scripts.tune_shadow
python -m scripts.tune_auto --test data/test         # ngưỡng chẩn đoán của chế độ Tự động
python -m scripts.shadow_benchmark                  # bảng RMSE/PSNR/SSIM + hình so sánh

# Nắn hình học trên DocUNet (MS-SSIM, LD, AD bằng Octave trong Docker)
python -m scripts.eval_docunet --help

# Đánh giá tổng quát với các cấu hình YAML (PSNR/SSIM/MS-SSIM/RMSE, LD proxy, CER/WER)
python -m scripts.evaluate --input data/test/shadow_jung/input --target data/test/shadow_jung/target \
  --configs configs/jung_shadow.yaml --output report/tables/jung_shadow.csv

# Độ bền khi tăng độ cong, so sánh bộ lọc, OCR chữ in
python -m scripts.sweep_warp_strength --clean data/raw_clean --variants 4
python -m scripts.compare_filters --clean data/raw_clean --limit 10
python -m scripts.evaluate_printed_ocr --help
```

Chỉ số ảnh chỉ tính trên các cặp ảnh đã căn pixel và không resize GT. Khi chấm theo cặp, các bước
phối cảnh và chỉnh nghiêng được tắt để giữ nguyên tọa độ. Không dò tham số trên `data/test/`.

### 1.6 Sinh dữ liệu tổng hợp để đánh giá (tùy chọn)

```bash
python -m scripts.render_pdf /path/to/pdfs --output data/raw_clean --dpi 150
python -m scripts.make_dataset --variants 8 --size 512 --seed 42          # bóng + mờ + nhiễu
python -m scripts.make_warp_dataset --variants 8 --size 512 --seed 42     # cong + backward map
```

- Dữ liệu được chia theo tài liệu nguồn với tỉ lệ khoảng 80/10/10 **trước** khi sinh biến thể.
  `manifest.json` lưu nguồn, seed và split.
- Backward map `bmap/*.npy` có dạng float32 H×W×2, tọa độ chuẩn hóa trong [-1,1], thứ tự (x,y),
  dùng `align_corners=True`. Dùng để chấm sai số nắn (`--bmap` của `scripts.evaluate`).

### 1.7 Kiểm thử và notebook

```bash
python -m pytest -q
python -m pip install -r requirements-notebooks.txt
python -m ipykernel install --user --name doc-restore --display-name "Python (doc-restore)"
```

Các notebook:
- `01_classical_exploration`: biên, deskew, FFT.
- `03_results_analysis`: tổng hợp kết quả.
- `04_filter_comparison`: so sánh các bộ lọc.

Lý thuyết và quy trình thực nghiệm chi tiết nằm trong [report/REPORT.md](report/REPORT.md).

---

## 2. Các bước thuật toán

```text
Đọc ảnh, tiền xử lý → Chẩn đoán → Phát hiện biên → Tách tờ giấy, nắn phối cảnh → Chỉnh nghiêng
→ Nắn cong → Khử bóng → Khử nhiễu → Khử mờ → Tăng tương phản, kiểu xuất → OCR / PDF
```

Mỗi bước có thể bật hoặc tắt bằng `modules={...}`. Bộ điều phối nằm ở [src/pipeline.py](src/pipeline.py).

### 2.1 Ba chế độ dùng những gì

**Tự động** (`--mode auto`, mặc định của `scan.py` và demo) dành cho người dùng không biết nên chọn gì.
Chế độ này chạy như **Quét tài liệu màu** (cột giữa của bảng dưới), và tự quyết thêm ba việc dựa trên
chẩn đoán ([src/diagnose.py](src/diagnose.py), đo trên ảnh thu về cạnh dài 1000 px):

| Chẩn đoán | Cách đo | Quyết định |
|---|---|---|
| Có tờ giấy rõ trên nền? | Tách giấy bằng GrabCut như chế độ quét | Có: nắn theo mép giấy (kèm UVDoc khi có lợi). Không: thử UVDoc trên cả ảnh (nhận khi dòng chữ thẳng hơn), rồi mới tìm tứ giác Canny (chỉ nhận khi bên ngoài tối hơn bên trong, để không cắt nhầm vào khung hình in trên trang) + homography, rồi chỉnh nghiêng Hough |
| Nhiễu muối tiêu | % điểm cực trị (≤ 8 hoặc ≥ 247) lệch trung vị 3×3 quá 60 mức | > 0,6 % → **lọc trung vị** |
| Nhiễu hạt | Ước lượng σ̂ nhiễu Immerkær (1996), bỏ vùng biên Canny | > 3,3 → **lọc song phương** d = 9, σ_color = 2,5 · 1,45 σ̂ (1,45: hiệu chỉnh σ̂ thấp hơn σ thật) |
| Mờ do rung tay | **Cepstrum** = IFFT(log \|FFT\|²): vệt rung dài L theo hướng θ tạo một *chấm* âm ở khoảng cách L theo hướng θ | Độ sâu chấm > 3,0 (ảnh có nhiễu: > 2,9) → **giải chập Wiener với PSF vệt thẳng** dài L, hướng θ (K = 0,01; có nhiễu: 0,1) |
| Mờ do lệch tiêu cự | Độ sắc biên = \|Laplacian\| / \|gradient\| trên 1 % biên mạnh nhất (ảnh có nhiễu: đo sau khi khử nhiễu NLM), cộng *vòng* âm trong cepstrum ở bán kính ≈ 2r − 1 | Độ sắc < 0,058 (có nhiễu: < 0,056), vòng ≥ 5 px và đủ sâu (> 3,35) → **Wiener với PSF hình đĩa** bán kính r (K = 0,01; có nhiễu: 0,1) |
| Nhòe khác | Độ sắc biên dưới ngưỡng nhưng không có vòng rõ | Độ sắc < 0,028 hoặc có nhiễu → **Wiener với PSF Gaussian** σ = 1,5 (K = 0,02; có nhiễu: 0,1); nhòe nhẹ hơn: không giải chập |
| Ảnh nét | — | Không làm nét (v1 dùng unsharp nhẹ a = 0,28; dò trên tune thấy bỏ đi tốt hơn) |

Khử nhiễu và giải chập chạy *trước* bước làm trắng giấy: nhiễu không bị khuếch đại, và mờ được khử trên ảnh
chụp gốc nơi nó xảy ra. Bước làm trắng giấy không cho nền tối hơn 40 % màu giấy, để hình in tối không bị tẩy
trắng (đánh đổi: khử bóng trên OSR giảm 0,24 dB). Ngưỡng được dò trên tập tune
(ảnh OSR thêm nhiễu/mờ ở ba mức và suy giảm kết hợp, `scripts/tune_auto.py`; vòng cải tiến v2 xem
[report/tables/v2/cai_tien_v2.md](report/tables/v2/cai_tien_v2.md)), kết quả kiểm tra ở [mục 3.4](#34-chế-độ-tự-động--độ-chính-xác-chẩn-đoán).

| Bước | **Quét tài liệu màu** (`--mode scan`, mặc định của `scan.py` và demo) | **Cổ điển** (`--mode classical`) |
|---|---|---|
| Tiền xử lý | Xoay theo EXIF, giới hạn cạnh dài 2600 px | Xoay theo EXIF, giới hạn cạnh dài 1800 px |
| Tìm và cắt trang | Ngưỡng độ sáng theo hàng → **GrabCut** (OpenCV) tách tờ giấy ở giữa → loại mảnh giấy dính mép (khớp đường thẳng Huber) | **Canny** → đóng hình thái → `findContours` + `approxPolyDP` tìm tứ giác ≥ 20 % ảnh; không thấy thì dùng cách tách giấy bên trái (không UVDoc) |
| Nắn phối cảnh / cong | Lưới nội suy theo **4 mép giấy cong** (`cv2.remap`), rơi về homography nếu lưới gập → nắn theo **đường kẻ biểu mẫu/bảng** → **UVDoc** (PyTorch, pretrained) chỉ được nhận khi đường kẻ còn thẳng, hoặc độ cong dòng chữ giảm ≤ 80 % và giữ ≥ 80 % mực | **Homography** 4 góc (`getPerspectiveTransform` + `warpPerspective`) |
| Chỉnh nghiêng | Tắt (đã nắn theo mép giấy) | **Hough** trên biên (có thể chọn projection profile, minAreaRect), giới hạn ±12° |
| Nắn cong dòng chữ | Tắt (do bước trên đảm nhận) | `dewarp_classic`: khớp đa thức bậc 2 cho các dòng chữ, nội suy độ lệch dọc |
| Khử bóng / làm trắng giấy | `whiten_paper`: **đóng hình thái** (nhân elip) + **lọc Gaussian** ước lượng nền ở ảnh nhỏ, chia từng kênh rồi kéo tương phản | `divide`: **giãn nở** + **lọc trung vị** nhân lớn, chia ảnh cho nền (chọn được `homomorphic` hoặc `frequency`) |
| Khử nhiễu | Tắt | **Bilateral** (chọn được mean, Gaussian, median, NLM, Wiener) |
| Làm nét | **Unsharp mask** nhẹ (a = 0,28) | **Unsharp mask** (a = 0,6); chọn được Wiener / Richardson–Lucy |
| Kiểu xuất | **Magic Color** (giữ màu), **Soft B/W** (đường cong gamma xám), **Sauvola** (ngưỡng cục bộ); xóa vết mực nhỏ sát mép bằng thành phần liên thông | Ảnh màu sau làm nét; tùy chọn CLAHE hoặc Sauvola (`modules`) |
| OCR / PDF | **Tesseract** qua `pytesseract`, PDF có lớp chữ | Như bên trái |

Tóm lại, **chế độ tự động** = chế độ quét + tự khử nhiễu, tự nhận dạng loại mờ để giải chập, và tự xử lý ảnh không có
nền bàn. **Chế độ quét** được tối ưu cho ảnh chụp một tờ giấy sáng trên nền tối hơn. Nó tự tách giấy,
nắn theo mép giấy và đường kẻ, dùng UVDoc khi có lợi, rồi xuất ảnh giống máy quét.
Chế độ này không cần chỉnh tham số. **Chế độ cổ điển** là chuỗi các thuật toán xử lý ảnh kinh điển
(Canny, homography, Hough, chia nền, bilateral, unsharp). Mỗi bước thay hoặc tắt được, phù hợp để học,
so sánh và ablation. Chế độ này hoàn toàn không dùng mạng nơ-ron.

Công cụ dùng chung: OpenCV (hầu hết phép xử lý ảnh), NumPy/SciPy (lọc Gaussian, trung vị, FFT),
scikit-image, PyTorch (chỉ để chạy UVDoc), Tesseract (OCR), PyMuPDF (đọc PDF), Gradio (demo).

### 2.2 Giới thiệu từng bước

**1. Đọc ảnh và tiền xử lý** ([preprocess.py](src/classical/preprocess.py))
Xoay ảnh theo hướng chụp ghi trong EXIF, rồi thu nhỏ để cạnh dài tối đa 1800 px (giữ tỉ lệ) cho các bước
sau chạy nhanh. Có thể bật cân bằng trắng *gray-world* để bù ánh đèn vàng.

**2. Chẩn đoán** ([diagnose.py](src/diagnose.py))
Tính các điểm heuristic: độ nét (phương sai Laplacian), mức bóng, độ cong dòng chữ. Chế độ Tự động dùng
thêm ba chỉ số đã hiệu chỉnh: mức nhiễu Immerkær, tỉ lệ nhiễu muối tiêu và độ sắc biên, để tự chọn bộ lọc
khử nhiễu và mức làm nét.

**3. Phát hiện biên** ([edge_detection.py](src/classical/edge_detection.py))
Có sẵn Sobel, Prewitt, Scharr, Laplacian, LoG và Canny. Bản đồ biên được dùng để tìm đường bao trang,
cho biến đổi Hough khi chỉnh nghiêng, và để đo độ nét.

**4. Tách tờ giấy và nắn phối cảnh** ([paper_segmentation.py](src/classical/paper_segmentation.py),
[detect_document.py](src/classical/detect_document.py))
Bước này tìm vùng giấy sáng ở giữa ảnh, tinh chỉnh bằng GrabCut, rồi loại các mảnh giấy khác dính vào mép.
Sau đó lấy đường bao bốn góc và dùng homography để kéo tứ giác tài liệu thành hình chữ nhật, đồng thời cắt
bỏ nền bàn. Nếu không tìm được đường bao đủ tin cậy, ảnh được giữ nguyên và có ghi cảnh báo.

**5. Chỉnh nghiêng — deskew** ([deskew.py](src/classical/deskew.py))
Ước lượng góc nghiêng của dòng chữ bằng một trong ba cách: biến đổi Hough trên đường thẳng, projection
profile (tìm góc làm histogram hàng sắc nét nhất), hoặc hình chữ nhật bao nhỏ nhất (minAreaRect).
Sau đó xoay bù, giới hạn trong ±12°.

**6. Nắn cong — dewarp** ([dewarp_classic.py](src/classical/dewarp_classic.py),
[form_dewarp.py](src/classical/form_dewarp.py), [scan.py](src/classical/scan.py))
- *Cổ điển:* nối các dòng chữ, khớp mỗi dòng bằng đa thức bậc 2, rồi nội suy độ lệch dọc cho cả trang.
  Cần ít nhất ba dòng chữ dài.
- *Biểu mẫu và bảng:* dò các đường kẻ in sẵn, rồi nội suy lưới lấy mẫu để các đường kẻ thẳng lại.
- *UVDoc pretrained* (chỉ trong chế độ quét): chỉ được nhận khi độ cong dòng chữ giảm thật và nội dung
  không bị mất.

**7. Khử bóng** ([shadow_removal.py](src/classical/shadow_removal.py))
Ảnh chụp có thể mô hình hóa là *I = R × L*: R là phản xạ của giấy và mực, L là chiếu sáng có bóng.
- `divide`: ước lượng nền giấy bằng giãn nở (xóa nét mực) cộng lọc trung vị nhân lớn, rồi chia ảnh cho nền.
- `homomorphic`: lấy log để biến tích thành tổng, rồi lọc bỏ tần số thấp (chiếu sáng) trên kênh L của Lab.
- `frequency` (**mới**, dựa trên FSENet, ICCV 2023): tách ảnh bằng tháp Laplacian. Nền giấy chỉ được
  ước lượng trên dải tần thấp (độ phân giải thấp, nhanh hơn khoảng 2 lần). Mỗi dải được nhân với hệ số
  *màu giấy / nền*. Màu giấy đích lấy từ vùng giấy được chiếu sáng, nên output giữ màu và độ sáng giấy
  thật thay vì ép về trắng 255.

**8. Khử nhiễu** ([denoise.py](src/classical/denoise.py))
- Mean và Gaussian làm trơn nhanh.
- Median loại nhiễu muối tiêu.
- Bilateral (mặc định) lấy trọng số theo cả khoảng cách lẫn chênh lệch màu, nên giữ được biên chữ.
- Non-Local Means trung bình các mảng ảnh giống nhau.
- Wiener không gian tự điều chỉnh theo phương sai cục bộ.

**9. Khử mờ** ([deblur.py](src/classical/deblur.py), [frequency.py](src/classical/frequency.py))
- Unsharp mask tăng nét: *I + a(I − G∗I)*.
- Wiener trong miền tần số *H\*/(|H|² + K)* và Richardson–Lucy lặp dùng để giải chập khi đã biết PSF.
  Hướng mờ chuyển động có thể ước lượng gợi ý từ phổ FFT.

**10. Tăng tương phản và kiểu xuất** ([binarize.py](src/classical/binarize.py))
- CLAHE cân bằng histogram cục bộ trên kênh sáng.
- *Magic Color* làm trắng giấy từng kênh mà vẫn giữ màu mực.
- *Đen trắng mềm* dùng đường cong xám.
- *Sauvola* nhị phân hóa bằng ngưỡng cục bộ *T = m(1 + k(s/128 − 1))*, sau đó xóa vết mực nhỏ sát mép.

**11. OCR và PDF** ([ocr.py](src/ocr.py))
Tesseract (`vie+eng`) đọc chữ và ghi PDF có lớp chữ để tìm kiếm.

---

## 3. Đánh giá kết quả

Mọi số liệu dưới đây đo trên bộ dữ liệu công khai có ground truth. Tham số được dò trên một tập riêng
và không dò trên tập test. Ảnh mẫu trong hình được lấy tự động theo phân vị điểm số, không chọn tay.

### 3.1 Khử bóng — kiểm tra chéo trên tập chưa từng thấy

Cách trình bày theo paper FSENet/SD7K: RMSE, PSNR, SSIM trên ảnh RGB nguyên kích thước.
Tham số được dò **chỉ trên OSR**, rồi chạy đúng một lần trên Jung và RDD.

| Phương pháp | OSR (tune) RMSE↓ | PSNR↑ | SSIM↑ | Jung (test) RMSE↓ | PSNR↑ | SSIM↑ | RDD (test) RMSE↓ | PSNR↑ | SSIM↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ảnh gốc | 38.00 | 17.14 | 0.907 | 47.75 | 14.87 | 0.879 | 50.44 | 16.17 | 0.832 |
| Water-Filling (ACCV'18) | – | – | – | **17.64** | **23.38** | **0.901** | – | – | – |
| divide (cũ, mặc định) | 60.62 | 12.64 | 0.882 | 33.65 | 17.94 | 0.870 | 67.31 | 12.37 | 0.791 |
| homomorphic | 58.55 | 12.90 | 0.886 | 27.80 | 19.61 | 0.879 | 43.49 | 15.72 | 0.842 |
| **frequency (mới)** | **25.53** | **20.44** | **0.934** | 30.70 | 18.99 | 0.893 | **21.26** | **22.93** | **0.895** |

Trên RDD (545 ảnh chưa từng thấy), `frequency` nâng PSNR từ 16.2 lên 22.9 dB, trong khi phương pháp cũ
còn làm ảnh kém hơn ảnh gốc. Trên Jung, Water-Filling vẫn tốt hơn.

**Ví dụ một ảnh Jung: thuật toán đã công bố và project.** Các cột: Input | output gốc do tác giả của Bako,
Kligler và Water-Filling công bố | kết quả của project | Target. Khung đỏ là vùng bóng đậm nhất, khung xanh
là vùng chữ nhiều chi tiết nhất; hàng dưới mỗi ảnh là hai vùng đó phóng to. Số dưới mỗi cột là PSNR / SSIM.
Ảnh được chọn tự động: bóng đậm nhất trong nhóm ảnh mà PSNR của project ở khoảng giữa (phân vị 40–60%).

```bash
python -m scripts.shadow_figure --dataset Jung --image rect_71.jpg --methods Input "Bako (ACCV'16)" \
  "Kligler (CVPR'18)" "Water-Filling (ACCV'18)" "frequency (ours, OSR-tuned)"
```

![So sánh khử bóng trên một ảnh Jung](report/figures/shadow_example_jung_rect_71.jpg)

**RDD, nhiều ảnh** (cột: Input | các phương pháp | Target; hàng dưới mỗi ảnh là vùng khung đỏ phóng to):

![So sánh khử bóng trên RDD](report/figures/shadow_benchmark_rdd.jpg)

**Jung**:

![So sánh khử bóng trên Jung](report/figures/shadow_benchmark_jung.jpg)

Hạn chế thấy rõ trong hình: phương pháp chia nền làm bạc màu các vùng ảnh hoặc hình tối lớn, vì coi
chúng là bóng. Bảng đầy đủ, ablation, số liệu tham khảo của FSENet, DocRes, BGShadowNet và phân tích nằm
trong [report/tables/shadow_cross_dataset.md](report/tables/shadow_cross_dataset.md).

### 3.2 Nắn hình học — DocUNet (130 ảnh cong, gấp, vò)

| Cấu hình | MS-SSIM ↑ | LD ↓ | AD ↓ |
|---|---:|---:|---:|
| Ảnh gốc | 0.250 | 20.61 | 0.984 |
| Cổ điển (phối cảnh + deskew + dewarp) | 0.339 | 17.01 | 0.865 |
| Chế độ scan của project | 0.392 | 15.29 | 0.698 |
| UVDoc (pretrained) | **0.559** | **6.62** | **0.294** |

![So sánh nắn hình học trên DocUNet](report/figures/docunet_comparison.jpg)

Phương pháp cổ điển cải thiện so với ảnh gốc nhưng còn xa mạng học sâu UVDoc, vì nếp gấp và vết vò cần
trường biến dạng cục bộ. Chi tiết trong [report/tables/docunet.md](report/tables/docunet.md).

### 3.3 OCR chữ in (Tesseract, 16 vùng chữ, 284 ký tự)

| Đầu vào | CER |
|---|---:|
| Ảnh chụp gốc | 9,15% |
| Magic Color | 2,82% |
| Đen trắng mềm | **2,46%** |
| Nhị phân Sauvola | 3,17% |

Chi tiết trong [report/tables/anh3_printed_ocr.md](report/tables/anh3_printed_ocr.md).

### 3.4 Chế độ Tự động — độ chính xác chẩn đoán và làm nét

Ngưỡng dò trên 237 ảnh OSR thêm suy giảm tổng hợp (`scripts/tune_auto.py`), rồi chấm trên 696 ảnh `data/test`
(Jung: sạch, nhiễu, muối tiêu, JPEG, ba loại mờ, bóng) không dùng khi dò:

| Quyết định | Balanced accuracy (tune) | Balanced accuracy (test) |
|---|---:|---:|
| Nhiễu hạt → lọc song phương | 100 % | 91,4 % |
| Nhiễu muối tiêu → lọc trung vị | 100 % | 88,5 % |
| Mờ do rung tay (chấm cepstrum) | 99,8 % | 99,1 % |
| Mờ đẳng hướng (độ sắc biên) | 98,2 % | 84,8 % |

Làm nét theo loại mờ (PSNR / SSIM trên tập test). "Unsharp" là cách làm nét của phiên bản trước (a = 1, σ = 2):

| Tập | Ảnh mờ | Unsharp | **Giải chập theo loại mờ** | Nhận dạng |
|---|---:|---:|---:|---|
| Mờ chuyển động (vệt 9 px) | 24,93 / 0,759 | 24,85 / 0,778 | **29,11 / 0,887** | 86/87 đúng |
| Mờ mất nét (đĩa r = 3) | 25,12 / 0,765 | 25,71 / 0,795 | **27,90 / 0,859** | 56 đĩa, 29 bỏ sót |
| Mờ Gaussian (σ = 1,5) | 26,11 / 0,814 | **27,32** / 0,862 | 26,82 / **0,868** | 65 đúng, 21 bỏ sót |

(Bảng trên là số của v1; số v2 ở [report/tables/v2/](report/tables/v2/).) Hạn chế còn lại: giải chập Wiener tạo viền mờ
("ringing") cạnh đường kẻ đậm; nội dung tuần hoàn rất đều (chữ lặp y hệt) có thể bị nhầm thành vệt rung.
Ngưỡng và độ chính xác ghi trong [report/tables/auto_thresholds.csv](report/tables/auto_thresholds.csv).
