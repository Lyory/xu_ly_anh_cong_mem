# Tư liệu cho báo cáo cuối kỳ: hình, bảng và số liệu theo từng đề mục

Mỗi mục liệt kê hình/bảng đã có trong repo, các con số chính và lưu ý khi diễn giải. Số liệu lấy trực tiếp từ
các file CSV/MD được nêu; chạy lại bằng các lệnh ở cuối file.

Quy ước dữ liệu (chi tiết: [tables/ch4_thiet_ke_thuc_nghiem.md](tables/ch4_thiet_ke_thuc_nghiem.md)):
**phân tích đặc trưng và dò tham số chỉ trên OSR (tập tune); mọi tập trong `data/test/` chỉ chạy một lần.**

---

## Chương 1. Đặt vấn đề

| Dùng cho | Tư liệu |
|---|---|
| Hình mở đầu: bài toán và kết quả | [figures/demo/01_tong_quan_che_do.png](figures/demo/01_tong_quan_che_do.png): 3 ảnh test (cong + bóng, mờ, nhiễu) × 3 chế độ |
| 1.3 Tổng quan phương pháp liên quan | Bảng baseline đã công bố trên Jung: [tables/jung_shadow.md](tables/jung_shadow.md) (Bako, Kligler, Water-Filling, rolling ball…); số FSENet/DocRes/BGShadowNet tham khảo trong [tables/shadow_cross_dataset.md](tables/shadow_cross_dataset.md); UVDoc trên DocUNet: [tables/docunet.md](tables/docunet.md) |

## Chương 2. Phân tích đặc trưng và mô hình suy giảm

Tập phân tích: 237 cặp OSR + suy giảm tổng hợp sinh từ GT OSR. Bảng thống kê: [tables/ch2/](tables/ch2/).

| Mục | Hình | Số liệu thống kê chính (file) |
|---|---|---|
| 2.1 Cấu trúc | [2_1_cau_truc.png](figures/ch2/2_1_cau_truc.png): histogram hai mode, profile chiếu ngang, biên Canny, mật độ mực theo khối, phân bố tỉ lệ mực | Mức giấy P90 = 206 ± 10; mực P5 = 67 ± 18; ngưỡng Otsu 130 ± 12; tỉ lệ pixel mực trung vị 10,2 % (P5–P95: 7,2–26,7 %); mật độ biên 10,3 % ([osr_stats_summary.csv](tables/ch2/osr_stats_summary.csv)) |
| 2.2 Hình học | [2_2_hinh_hoc.png](figures/ch2/2_2_hinh_hoc.png): đường bao giấy không phải tứ giác, dòng chữ khớp đa thức, phân bố hướng gradient, trường biến dạng bmap, độ cong dòng chữ | Độ cong dòng chữ trên DocUNet: ảnh chụp trung vị 3,28 px so với scan phẳng 0,37 px (@ rộng 1000 px) ([ch5/curvature.md](tables/ch5/curvature.md)) |
| 2.3 Chiếu sáng | [2_3_chieu_sang.png](figures/ch2/2_3_chieu_sang.png): L = I/R, intensity profile, phổ log L vs log R, năng lượng tích lũy | 90 % năng lượng của log L nằm dưới 0,0074 chu kỳ/px (trung vị 237 ảnh), so với 0,334 cho log R (chênh khoảng 45 lần); bóng làm tối còn L ≈ 0,55 (P2) và phủ trung bình 26 % ảnh ([osr_stats_summary.csv](tables/ch2/osr_stats_summary.csv)) |
| 2.4 Nhiễu | [2_4_nhieu.png](figures/ch2/2_4_nhieu.png): phân bố n Gaussian / xung, độ lệch cục bộ, σ ước lượng vs σ thật, % xung ước lượng vs thật | Ảnh sạch có σ ước lượng 0,96; σ thật 10 → 6,88; 15 → 10,13; 30 → 19,6 (ước lượng thấp khoảng 1/3 do bỏ vùng biên và bão hòa 255); % xung 2 % → 1,75 % ([osr_noise_summary.csv](tables/ch2/osr_noise_summary.csv)) |
| 2.5 Độ sắc nét | [2_5_do_sac_net.png](figures/ch2/2_5_do_sac_net.png): profile, \|∇I\|, phổ FFT, cepstrum, PSF cho 4 trường hợp; [2_5b_phan_bo_dac_trung_mo.png](figures/ch2/2_5b_phan_bo_dac_trung_mo.png); thêm [demo/07b_cepstrum_psf.png](figures/demo/07b_cepstrum_psf.png) | Độ sắc biên: sạch 0,088 ± 0,016, Gaussian 0,028, mất nét 0,034, **chuyển động 0,076** (gần ảnh sạch, nên đặc trưng này không phát hiện được mờ chuyển động); spot cepstrum: chuyển động 5,29 ± 0,59 so với các loại còn lại ≤ 1,66; đáy vòng cepstrum: mất nét = 5 px (r = 3 → 2r − 1), Gaussian = 3 ([osr_blur_summary.csv](tables/ch2/osr_blur_summary.csv)) |
| 2.6 Mô hình tổng hợp | Bảng ở cuối mục này | – |

**Bảng gợi ý cho 2.6 (đặc trưng → phương pháp):**

| Suy giảm | Mô hình | Đặc trưng khai thác | Bằng chứng | Phương pháp | Giả thiết / giới hạn |
|---|---|---|---|---|---|
| Phối cảnh, cong | x' = H·x; x' = x + d(x, y) trơn | đường bao giấy, dòng chữ, hướng gradient | đa giác xấp xỉ 6 đỉnh; độ cong 3,28 px so với 0,37 px | GrabCut + lưới 4 mép; homography; đa thức dòng chữ; UVDoc có điều kiện | giấy sáng trên nền tối hơn; nếp gấp/vò cần trường biến dạng cục bộ |
| Bóng, chiếu sáng | I = L·R, L tần số thấp | nền B (giãn nở + trung vị), dải thấp tháp Laplacian | log L tập trung dưới 0,0074 chu kỳ/px | chia nền, đồng hình, đa dải tần, làm trắng giấy | vùng hình tối rộng hơn nhân lọc bị coi là bóng |
| Nhiễu hạt | I = R + n, n ~ N(0, σ²) | σ Immerkær ngoài vùng biên | phân bố n khớp N(0, 15²) | lọc song phương (bảo toàn biên) | σ bị ước lượng thấp khoảng 1/3 |
| Nhiễu xung | điểm 0/255 thưa | \|I − median₃ₓ₃\| tại điểm cực trị | % xung ước lượng gần đúng | lọc trung vị | – |
| Mờ | g = h * f + n | độ sắc biên; chấm/vòng âm cepstrum | chuyển động: spot 5,3 so với ≤ 1,7 | Wiener với PSF theo loại; unsharp | PSF không đổi trên toàn ảnh; nhiễu làm hỏng cepstrum |

## Chương 3. Phương pháp

| Mục | Hình |
|---|---|
| 3.1 Kiến trúc | [3_1_so_do_khoi.png](figures/ch3/3_1_so_do_khoi.png) (có ghi chú thứ tự các bước theo từng chế độ); bảng so sánh 3 chế độ trong README mục 2.1 |
| 3.2 Phân đoạn | [3_2_phan_doan_tai_lieu.png](figures/ch3/3_2_phan_doan_tai_lieu.png), [demo/03_phat_hien_bien.png](figures/demo/03_phat_hien_bien.png) (6 toán tử biên) |
| 3.3 Hình học | [3_3a_chinh_nghieng.png](figures/ch3/3_3a_chinh_nghieng.png) (Hough: ước lượng 6,71° cho ảnh nghiêng 7°; projection profile 6,5°), [3_3b_nan_dong_chu.png](figures/ch3/3_3b_nan_dong_chu.png) (độ cong 5,05 → 2,48 px), [demo/04_nan_hinh_hoc.png](figures/demo/04_nan_hinh_hoc.png) |
| 3.4 Khử bóng | [3_4_khu_bong_da_dai.png](figures/ch3/3_4_khu_bong_da_dai.png) (dải thấp/cao, nền B, hệ số g, bộ lọc đồng hình), [demo/05_khu_bong.png](figures/demo/05_khu_bong.png) |
| 3.5 Khử nhiễu | [3_5_bao_toan_bien.png](figures/ch3/3_5_bao_toan_bien.png) (profile qua biên bậc, trọng số song phương), [demo/06_khu_nhieu.png](figures/demo/06_khu_nhieu.png) |
| 3.6 Khử mờ | [3_6_wiener.png](figures/ch3/3_6_wiener.png) (OTF và đáp ứng Wiener theo K), [demo/07_khu_mo.png](figures/demo/07_khu_mo.png), [demo/07b_cepstrum_psf.png](figures/demo/07b_cepstrum_psf.png) |
| 3.7 Auto | [3_7_luu_do_auto.png](figures/ch3/3_7_luu_do_auto.png) (lưu đồ với ngưỡng thật); ngưỡng và độ chính xác khi dò: [tables/auto_thresholds.csv](tables/auto_thresholds.csv) |
| 3.8 Tương phản, OCR | [3_8a_nhi_phan_hoa.png](figures/ch3/3_8a_nhi_phan_hoa.png) (Otsu, Gaussian thích nghi, Sauvola, CLAHE), [3_8b_ocr_khung_tu.png](figures/ch3/3_8b_ocr_khung_tu.png), [demo/08_kieu_xuat.png](figures/demo/08_kieu_xuat.png) |
| Từng bước theo chế độ | [demo/02_cac_buoc_anh1_cong_bong.png](figures/demo/02_cac_buoc_anh1_cong_bong.png), [02_cac_buoc_anh2_mo.png](figures/demo/02_cac_buoc_anh2_mo.png), [02_cac_buoc_anh3_nhieu.png](figures/demo/02_cac_buoc_anh3_nhieu.png) |
| Giao diện demo | [demo/09_giao_dien_demo_anh_cong.png](figures/demo/09_giao_dien_demo_anh_cong.png), [09b_giao_dien_demo_anh_mo.png](figures/demo/09b_giao_dien_demo_anh_mo.png) (Gradio, chế độ Tự động; thời gian 41 giây ở ảnh đầu tiên gồm cả thời gian nạp UVDoc, và lúc chụp có thực nghiệm khác chạy song song) |

## Chương 4. Thiết kế thực nghiệm

Toàn bộ nằm trong [tables/ch4_thiet_ke_thuc_nghiem.md](tables/ch4_thiet_ke_thuc_nghiem.md): bảng vai trò dữ liệu
(phân tích / dò tham số / test), định nghĩa chỉ số, giao thức, môi trường và bảng tham số trích từ mã nguồn.

## Chương 5. Kết quả và thảo luận

> Mục 5.1–5.7 là **thực nghiệm lần 1 (v1, tag git `v1-truoc-cai-tien`)**, bảng và hình đã đóng băng trong
> `tables/v1/` và `figures/v1/`. Mục 5.8 là vòng cải tiến và thực nghiệm lại (v2); các thư mục `tables/ch5/`,
> `figures/ch5/` hiện chứa số của v2.

### 5.1 Hiệu chỉnh hình học

- Hình: [ch5/5_1_hinh_hoc.png](figures/v1/ch5/5_1_hinh_hoc.png) (box plot MS-SSIM, LD theo ảnh; độ cong sau nắn),
  [docunet_comparison.jpg](figures/docunet_comparison.jpg), [warp_sweep.png](figures/warp_sweep.png).
- Bảng DocUNet ([tables/docunet.md](tables/docunet.md)): MS-SSIM / LD: ảnh gốc 0,250 / 20,61; cổ điển 0,339 / 17,01;
  quét 0,392 / 15,29; UVDoc 0,559 / 6,62.
- Kiểm chứng đặc trưng ([ch5/curvature.md](tables/v1/ch5/curvature.md)): trung vị độ cong dòng chữ 3,28 px (ảnh gốc) →
  2,50 (cổ điển) → 1,71 (quét) → 1,64 (auto) → 1,15 (chỉ UVDoc); scan phẳng 0,37.
- Tỉ lệ dùng UVDoc: auto/scan tách được giấy ở 90 % ảnh và nhận UVDoc ở 55 % ([ch5/timing.md](tables/v1/ch5/timing.md)).

### 5.2 Khử bóng

- Bảng chéo tập dữ liệu (tham số dò trên OSR): [tables/shadow_benchmark.md](tables/shadow_benchmark.md). RDD:
  ảnh gốc 16,17 dB → frequency 22,93 dB; Jung: Water-Filling 23,38 dB vẫn tốt nhất.
- Hình: [shadow_example_jung_rect_71.jpg](figures/shadow_example_jung_rect_71.jpg),
  [shadow_benchmark_rdd.jpg](figures/shadow_benchmark_rdd.jpg), [ch5/5_2_do_deu_chieu_sang.png](figures/v1/ch5/5_2_do_deu_chieu_sang.png).
- Kiểm chứng đặc trưng ([ch5/shadow_features.md](tables/v1/ch5/shadow_features.md)), độ không đều nền
  (P90 − P10)/P90: Jung 0,320 → frequency 0,073, whiten 0,030 (GT 0,168); RDD 0,549 → frequency 0,061, whiten
  0,260 (GT 0,174).
- Lưu ý: `divide` cho nền gần như phẳng (0,008–0,023) nhưng PSNR thấp vì tẩy bạc vùng hình tối. Mốc tham chiếu
  là giá trị của GT, không phải 0. Làm trắng giấy (scan/auto) trên RDD có trung vị 0,14 (gần GT), nhưng trung
  bình 0,26 vì phân bố có đuôi dài: khoảng 1/4 số ảnh trên 0,5, và 15/545 ảnh xấp xỉ 1 (nền ở vùng bóng sâu bị
  kéo về đen, do sàn nền 40 % không cho chia đủ).

### 5.3 Khử nhiễu và khử mờ

- Bộ lọc trên cùng ảnh nhiễu ([ch5/filters.md](tables/v1/ch5/filters.md), [5_3a_bo_loc.png](figures/v1/ch5/5_3a_bo_loc.png)):
  - Gaussian σ=15: NLM tốt nhất về PSNR/SSIM (31,22 dB / 0,912) nhưng F1 biên thấp hơn (0,916) và chậm nhất;
    bilateral 29,66 / 0,746, **F1 biên cao nhất 0,973**, nhưng còn σ dư 3,76 (so với khoảng 0,9 ở các bộ lọc
    khác).
  - Muối tiêu 2 %: trung vị vượt trội (28,15 dB / 0,893 / F1 0,957); bilateral và NLM gần như không có tác dụng.
  - JPEG Q=30: chỉ bilateral cải thiện nhẹ (31,79 so với 31,12 dB); các bộ lọc tuyến tính làm kém đi.
- Khử mờ ([ch5/deblur.md](tables/v1/ch5/deblur.md), [5_3b_khu_mo.png](figures/v1/ch5/5_3b_khu_mo.png)): Wiener chỉ tốt khi
  PSF đúng loại: chuyển động 24,93 → 28,41 dB (PSF từ cepstrum), mất nét 25,12 → 29,30 (PSF đĩa), Gaussian
  26,11 → 27,26 (PSF Gaussian); dùng sai PSF làm kém đi (PSF đĩa trên ảnh mờ chuyển động: 20,94). Auto: 29,11 /
  27,90 / 26,82. Unsharp gần như không đổi (+0,1–0,6 dB). Richardson–Lucy chậm hơn Wiener khoảng 13 lần và kém
  hơn.
- Kiểm chứng đặc trưng: độ sắc biên tăng theo đúng thứ tự PSNR (ví dụ mất nét 0,037 → 0,082 với PSF đĩa; GT 0,131).

### 5.4 Cơ chế thích nghi

- Ma trận quyết định ([ch5/diagnosis.md](tables/v1/ch5/diagnosis.md), [5_4a_ma_tran_chan_doan.png](figures/v1/ch5/5_4a_ma_tran_chan_doan.png)):
  khử nhiễu đúng 93,1 % trên 1415 ảnh test; mờ chuyển động nhận đúng 98,9 %, Gaussian 74,7 %, mất nét 64,4 %;
  ảnh sạch, bóng, JPEG gần như không bị báo nhầm (≤ 2 %). Balanced accuracy khi dò so với khi test:
  [tables/auto_thresholds.csv](tables/auto_thresholds.csv).
- **Thất bại khi suy giảm chồng nhau:** trên tập kết hợp, mờ bị bỏ sót ở 98,9 % ảnh và nhiễu σ=10 chỉ được phát
  hiện ở 27,6 %. Đã kiểm chứng bằng điểm đặc trưng trong `diagnosis.csv` (trung vị): nhiễu làm độ sắc biên tăng
  lên 0,14–0,17 (cao hơn cả ảnh sạch 0,088), nên mờ bị coi là nét; spot cepstrum của mờ chuyển động giảm từ 5,27
  (khi chỉ có mờ) xuống 2,91, dưới ngưỡng 3,6; σ ước lượng 6,69, sát dưới ngưỡng 6,7.
- Ba chế độ trên từng tập ([ch5/modes.md](tables/v1/ch5/modes.md), [5_4b_che_do_theo_tap.png](figures/v1/ch5/5_4b_che_do_theo_tap.png)):
  auto có SSIM cao nhất trên muối tiêu (0,791), mờ chuyển động (0,891), mất nét (0,860), Gaussian (0,863).
- **Lưu ý diễn giải PSNR\*:** chế độ quét/auto ánh xạ tông màu phi tuyến (giấy → trắng, kéo tương phản), còn GT
  là ảnh chụp có giấy xám. Bù sáng tuyến tính không bù được, nên PSNR\* của scan/auto thấp hơn ảnh vào trên các
  tập nhiễu/JPEG/mờ dù ảnh nhìn rõ hơn. Khi đánh giá phục hồi nên dựa vào SSIM, F1 biên, độ sắc biên và OCR.

### 5.5 OCR

- [ch5/ocr.md](tables/v1/ch5/ocr.md), [5_5_ocr.png](figures/v1/ch5/5_5_ocr.png), [3_8b_ocr_khung_tu.png](figures/ch3/3_8b_ocr_khung_tu.png).
- DocUNet 130 ảnh (văn bản chuẩn = OCR của bản scan phẳng, giao thức DewarpNet/DocTr): CER trung bình 0,592 (gốc)
  → 0,499 (cổ điển) → 0,418 (quét) → 0,422 (auto) → 0,402 (chỉ UVDoc); trung vị 0,603 → 0,366 (auto) → 0,253
  (UVDoc). Tập con nhiều chữ (108 ảnh): 0,573 → 0,379 (auto).
- Đo cũ trên vùng chữ in của một ảnh thật: [tables/anh3_printed_ocr.md](tables/anh3_printed_ocr.md) (CER 9,15 % → 2,46 %).

### 5.6 Ablation và độ nhạy tham số

- Ablation trên tập kết hợp ([ch5/ablation.md](tables/v1/ch5/ablation.md), [5_6a_ablation.png](figures/v1/ch5/5_6a_ablation.png)),
  PSNR\* so với cấu hình đầy đủ:
  - Quan trọng nhất là khử bóng / làm trắng giấy: bỏ đi thì −3,97 dB (cổ điển), −2,79 dB (auto). Tiếp theo là khử
    nhiễu: −1,50 / −0,69 dB, SSIM giảm mạnh (−0,23 / −0,12).
  - **Làm nét có hại khi còn nhiễu:** bỏ làm nét được +0,68 (cổ điển), +0,73 dB (auto). Đổi thứ tự sang làm nét
    trước khử nhiễu: −0,56 dB (cổ điển). Làm trắng giấy trước khử nhiễu (thứ tự cổ điển áp cho auto): −0,19 dB,
    SSIM −0,046, phù hợp lập luận "khử nhiễu trước khi kéo tương phản".
  - Nắn dòng chữ không ảnh hưởng trên ảnh phẳng (−0,01). Thay chia nền bằng frequency: +0,37 dB.
- Độ nhạy tham số (chỉ trên tune OSR): [5_6b_do_nhay_tham_so.png](figures/v1/ch5/5_6b_do_nhay_tham_so.png),
  [ch5/sensitivity_wiener.csv](tables/v1/ch5/sensitivity_wiener.csv), [sensitivity_bilateral.csv](tables/v1/ch5/sensitivity_bilateral.csv),
  [sensitivity_thresholds.csv](tables/v1/ch5/sensitivity_thresholds.csv), lưới khử bóng [tables/osr_shadow_tuning.csv](tables/osr_shadow_tuning.csv).
  - Wiener (60 ảnh OSR, mờ chuyển động 9 px): sai độ dài PSF ±40 % làm PSNR giảm 7–8 dB (K = 0,01: 25,28 dB khi
    đúng độ dài, 18,60 khi ngắn hơn 40 %, 17,26 khi dài hơn 40 %). K tối ưu phụ thuộc nhiễu: không nhiễu thì K =
    0,003 (27,12 dB); nhiễu σ = 3 thì K = 0,01 (23,13 dB), còn K = 0,001 tụt xuống 18,06. Đây là căn cứ chọn K = 0,01
    cho ảnh chụp thật.
  - Song phương (nhiễu σ = 15): PSNR tăng mạnh khi σ_color tăng từ 5 lên 25–50, rồi giảm ở 100 (nhòe biên).
    Mặc định của dự án (d = 5, σ_color = 25) đạt 29,52 dB / F1 0,991; tốt nhất trên lưới là d = 9, σ_color = 50
    (32,12 dB). Mặc định kém khoảng 2,6 dB, là điểm có thể cải thiện (σ_color khoảng 3σ nhiễu).
  - Ngưỡng chẩn đoán (balanced accuracy trên tune): khoảng ngưỡng còn đạt ≥ 95 % khá rộng với σ nhiễu (1,7–10,0,
    đang dùng 6,7) và spot cepstrum (1,8–4,2, đang dùng 3,6); hẹp với độ sắc biên (0,040–0,068, đang dùng 0,042,
    nằm sát mép dưới) và % xung (0,19–1,28, đang dùng 1,1). Hai ngưỡng sau nhạy hơn, khớp với độ chính xác khi test
    thấp hơn (84,8 % và 88,5 %).
  - Khử bóng frequency: lưới kích thước nhân × phân vị màu giấy trên OSR (hình 5_6b, ô dưới phải).

### 5.7 Thảo luận tổng thể

- Chi phí ([ch5/timing.md](tables/v1/ch5/timing.md), [5_7a_thoi_gian.png](figures/v1/ch5/5_7a_thoi_gian.png)), 130 ảnh
  DocUNet, CPU i5-1240P, 1 tiến trình: cổ điển 2,36 s/ảnh, quét 2,03, auto 2,09. Bước tốn nhất của scan/auto là
  tách giấy + UVDoc (0,85 s); của cổ điển là khử nhiễu bilateral (0,60 s). Phần "khác" khoảng 0,8–0,9 s là hàm
  `diagnose()` chạy ở mọi chế độ. Thời gian tăng gần tuyến tính theo số megapixel
  ([timing_resolution.csv](tables/v1/ch5/timing_resolution.csv)).
- Ca thất bại (chọn tự động: 3 ảnh mà auto làm CER tăng nhiều nhất): [5_7b_ca_that_bai.png](figures/v1/ch5/5_7b_ca_that_bai.png):
  hóa đơn chữ đơn cách in nhạt (CER 1,00 → 1,70) và trang bị tách giấy cắt mất phần đầu, lộ nền bàn (23_1).
- Các giới hạn khác đã có số liệu: suy giảm chồng nhau làm hỏng chẩn đoán (5.4); hình học cổ điển còn xa UVDoc
  trên nếp gấp/vò (5.1); làm trắng giấy không xử lý được bóng sâu (5.2).

### 5.8 Cải tiến dựa trên hạn chế đã phát hiện và thực nghiệm lại (v2)

Tài liệu đầy đủ: **[tables/v2/cai_tien_v2.md](tables/v2/cai_tien_v2.md)**. Gồm: bảng thay đổi kèm bằng chứng trên tập
tune, kết quả test chạy một lần, hạn chế còn lại kèm nguyên nhân, và câu trả lời "tại sao dùng hệ thống này".

| Dùng cho | Tư liệu |
|---|---|
| Bảng tổng thể: các chế độ v1/v2 và phương pháp đối chứng (NLM, trung vị, unsharp, pipeline đơn giản, Water-Filling) | [tables/v2/overall.md](tables/v2/overall.md): thứ hạng trung bình theo SSIM, auto v2 đứng đầu (3,80) |
| Bảng theo mức độ nhẹ/vừa/nặng | [tables/v2/severity.md](tables/v2/severity.md), hình [v2_theo_muc_do.png](figures/v2/v2_theo_muc_do.png) |
| Bảng trước/sau cải tiến | [tables/v2/before_after.md](tables/v2/before_after.md) (22 tập × 3 chế độ), [diagnosis_compare.md](tables/v2/diagnosis_compare.md), [docunet_compare.md](tables/v2/docunet_compare.md), hình [v2_truoc_sau.png](figures/v2/v2_truoc_sau.png) |
| Tỉ lệ ảnh cải thiện / không đổi / suy giảm | [tables/v2/outcome.md](tables/v2/outcome.md): auto v2 50,4 / 9,2 / 40,4 % (v1: 40,6 / 5,5 / 53,8 %) |
| Đánh giá trực quan có hệ thống | 6 hình [figures/v2/v2_ca_*.png](figures/v2/) (ca tốt nhất / trung vị / tệ nhất chọn tự động, 6 cột gồm GT, vùng phóng to ×3, SSIM/PSNR*, quyết định chẩn đoán), ghi chú [truc_quan.md](figures/v2/truc_quan.md) |
| Bằng chứng dò tham số (chỉ tập tune) | [tables/v2/tune/](tables/v2/tune/), [tables/auto_thresholds.csv](tables/auto_thresholds.csv), script [scripts/tune_v2/](../scripts/tune_v2/README.md) |

Số chính (v1 → v2): `combined` SSIM 0,358 → 0,651; phát hiện nhiễu/mờ trên `combined` 27,6/1,1 % → 82,8/75,9 %;
DocUNet LD (auto) 15,53 → 9,06, trên nửa giữ lại 13,94 → 7,90 (UVDoc riêng 8,04); CER OCR trung vị 0,366 → 0,193
(UVDoc riêng 0,253); thời gian auto 2,09 → 1,22 s/ảnh. Kém đi: muối tiêu, JPEG nặng (chấm cepstrum giả do dòng chữ
đều / khối 8×8), mờ Gaussian vừa/nặng và mất nét nặng. Chi tiết ở mục 3 của tài liệu v2.

## Chương 6. Kết luận

Gợi ý căn cứ cho 6.2 (hạn chế) và 6.3 (hướng phát triển), đều có số liệu ở trên. Các hạn chế của v1 (chẩn đoán trên
ảnh nhiều suy giảm, σ bị ước lượng lệch, làm nét khi còn nhiễu, chưa tận dụng UVDoc) đã được xử lý và kiểm chứng ở
5.8. Hạn chế còn lại sau v2: chấm cepstrum giả trên văn bản dòng đều và JPEG nặng; ngưỡng giải chập Gaussian chuyển
tập kém; nhiễu rất nặng (NLM tốt hơn); bóng sâu với làm trắng giấy; nếp gấp cục bộ; classical chậm hơn do bilateral
d = 9 (mục 3 của [tables/v2/cai_tien_v2.md](tables/v2/cai_tien_v2.md)).

## Tái lập

```bash
python -m scripts.make_test_sets                 # sinh data/test/<loại> và data/test/combined (seed 0)
python -m scripts.report_experiments docunet-run # tuần tự, khoảng 17 phút
python -m scripts.report_experiments all         # các thực nghiệm còn lại
python -m scripts.report_ch2_analysis            # hình và bảng chương 2
python -m scripts.report_ch3_methods             # hình chương 3
python -m scripts.report_ch5_figures             # hình chương 5
python -m scripts.report_demo_figures            # hình demo 3 ảnh
```

Vòng cải tiến v2 (tập tune, chạy lại v1 từ worktree, bảng so sánh): xem mục 5 của
[tables/v2/cai_tien_v2.md](tables/v2/cai_tien_v2.md).
