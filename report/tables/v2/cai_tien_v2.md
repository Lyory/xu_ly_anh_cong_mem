# Vòng cải tiến v2: từ hạn chế phát hiện được đến kiểm thử lại

Phiên bản trước cải tiến được gắn tag git `v1-truoc-cai-tien`. Mọi số "v1" bên dưới là **chạy lại mã v1 trên cùng ảnh,
cùng chỉ số**: số v1 chạy lại khớp tuyệt đối `report/tables/v1/ch5/modes.csv` (3 984 dòng, sai lệch 0).

**Quy trình:** Phân tích → Thiết kế → Thực nghiệm (v1) → Phát hiện hạn chế → Cải tiến (dò **chỉ trên tập tune**) →
Thực nghiệm lại (**chạy test một lần**) → So sánh → Kết luận. Phát hiện "làm nét gây hại" của v1 đến từ tập test
`combined`, nên v2 không dùng lại số đó: mọi quyết định được kiểm chứng lại trên tập tune mới `data/tune/osr_synth`
(GT OSR + 6 loại suy giảm × 3 mức + bóng + kết hợp, 237 ảnh mỗi tập). Thiết kế hình học chọn trên DocUNet tài liệu
1–32; nửa 33–65 giữ lại để kiểm chứng.

## 1. Những gì đã thay đổi và vì sao

| # | Hạn chế của v1 (bằng chứng) | Thay đổi ở v2 | Bằng chứng trên tập tune |
|---|---|---|---|
| 1 | Nhiễu làm độ sắc biên tăng nên ảnh mờ bị coi là nét: chỉ 1,1 % ảnh `combined` được phát hiện mờ | Đo độ sắc biên trên ảnh **đã khử nhiễu** (NLM h = 1,2·σ̂, chỉ dùng để phân tích) với ngưỡng riêng cho ảnh có nhiễu; ngưỡng cepstrum riêng khi có nhiễu | Độ sắc biên sau NLM tách được ảnh mờ khỏi ảnh nhiễu: balanced accuracy 1,000 (ngưỡng 0,056); chấm cepstrum khi có nhiễu: 0,971 |
| 2 | σ̂ Immerkær thấp hơn σ thật khoảng 1/3, ngưỡng 6,7 dò trên một mức nhiễu: 27,6 % ảnh `combined` được phát hiện nhiễu | Dò lại ngưỡng trên đủ ba mức + tập kết hợp: σ̂ > 3,3; xung > 0,6 %; hệ số hiệu chỉnh σ thật ≈ 1,45·σ̂ | Ngưỡng nhiễu: balanced accuracy 0,793 → 1,000; xung: 0,858 → 0,988 (`report/tables/auto_thresholds.csv`) |
| 3 | Bilateral d = 5, σc = 25 thấp hơn cấu hình tốt nhất khoảng 2,6 dB (khảo sát tham số) | Bilateral **thích nghi**: d = 9, σc = 2,5·(1,45·σ̂). Dùng ở cả auto và classical | PSNR ở σ = 5/15/30: v1 37,76/29,44/20,09 → v2 39,71/32,33/27,13 dB; hơn cả NLM thích nghi (37,95/31,90/25,47) về PSNR và F1 biên (`tune/denoise_grid.csv`) |
| 4 | Ablation: bước làm nét làm giảm chất lượng | Auto **không làm nét khi không phát hiện mờ**; Wiener trên ảnh nhiễu dùng K = 0,1; mờ Gaussian nhẹ (độ sắc ≥ 0,028) không giải chập | Bỏ làm nét nhẹ: ảnh sạch +0,85 dB, JPEG +0,9 dB, bóng +0,7 dB; K = 0,1 trên `combined`: SSIM 0,542 → 0,732; ngưỡng 0,028: SSIM trung bình 0,804 → 0,826 (`tune/e2e_variants_*.csv`, `tune/gaussian_deconv_gate.csv`) |
| 5 | Mờ Gaussian nhẹ có đáy cepstrum ngẫu nhiên, bị nhận nhầm thành mất nét rồi giải chập sai (phát hiện khi dò v2) | Chỉ kết luận mất nét khi vòng cepstrum đủ **sâu** (> 3,35) | Mờ Gaussian nhẹ: SSIM 0,340 → 0,776 khi thêm cổng độ sâu, 0,865 khi thêm cả ngưỡng mục 4 |
| 6 | Chưa tận dụng UVDoc: chế độ quét LD 15,0, chỉ UVDoc 6,6 | Trang chữ: UVDoc trên khung bao giấy (lề 5 % là nền thật, bỏ viền xám nhân tạo và làm mờ mép). Không tách được giấy: thử UVDoc trên cả ảnh. Nhánh biểu mẫu/bảng giữ như v1 (ảnh form thật cho kết quả tốt hơn) | DocUNet 1–32: LD 15,92 → 9,68 (`tune/geometry_docunet_1_32_*.csv`) |
| 7 | Auto chậm hơn quét | `diagnose()` (dò dòng chữ, khoảng 1 s/ảnh) chỉ chạy khi `adaptive=True`; UVDoc chỉ nạp một lần cho mỗi `DocRestorer` (v1 nạp lại ở mỗi ảnh) | – |

## 2. Kết quả kiểm thử lại (chạy một lần trên tập test)

| Tiêu chí | v1 | v2 | Mốc so sánh | Bảng |
|---|---|---|---|---|
| Thứ hạng TB theo SSIM trên 10 tập (11 phương pháp) | auto 5,40 | **auto 3,80 (hạng 1)** | ảnh vào 4,80; NLM 8,20; pipeline đơn giản 6,90 | [overall.md](overall.md) |
| `combined` SSIM / PSNR* | 0,358 / 18,04 | **0,651 / 19,69** | classical v2 0,535; NLM 0,592 | [overall.md](overall.md) |
| Phát hiện nhiễu / mờ trên `combined` | 27,6 % / 1,1 % | **82,8 % / 75,9 %** | – | [diagnosis_compare.md](diagnosis_compare.md) |
| Chẩn đoán trên 2 459 ảnh test: khử nhiễu đúng / phát hiện mờ đúng / đúng loại mờ | 88,3 / 84,7 / 50,3 % | **95,1 / 91,9 / 71,6 %** | – | [diagnosis_compare.md](diagnosis_compare.md) |
| Ảnh cải thiện / suy giảm (ΔSSIM ±0,01, 2 372 ảnh) | 40,6 / 53,8 % | **50,4 / 40,4 %** | NLM 15,0 / 77,4 %; pipeline đơn giản 15,1 / 78,8 % | [outcome.md](outcome.md) |
| Nhiễu Gaussian σ = 5 / 15 / 30 (SSIM) | 0,743 / 0,573 / 0,252 | **0,905 / 0,840 / 0,670** | NLM 0,843 / 0,844 / **0,827** | [severity.md](severity.md) |
| DocUNet auto, MS-SSIM / LD: tài liệu 33–65 (giữ lại) | 0,423 / 13,94 | **0,522 / 7,90** | chỉ UVDoc 0,577 / 8,04 | [docunet_compare.md](docunet_compare.md) |
| DocUNet auto, MS-SSIM / LD: cả 130 ảnh | 0,393 / 15,53 | **0,499 / 9,06** | chỉ UVDoc 0,556 / 7,18 | [docunet_compare.md](docunet_compare.md) |
| OCR DocUNet, CER TB / trung vị | 0,422 / 0,366 | **0,355 / 0,193** | chỉ UVDoc 0,402 / 0,253 | [../ch5/ocr.md](../ch5/ocr.md) |
| Độ cong dòng chữ trung vị (px) | 1,64 | **1,25** | chỉ UVDoc 1,15; scan phẳng 0,37 | [../ch5/curvature.md](../ch5/curvature.md) |
| Thời gian auto trên DocUNet (s/ảnh, CPU, tuần tự) | 2,09 | **1,22** | quét v2 1,42 (v1 2,03) | [../ch5/timing.md](../ch5/timing.md) |

Theo từng tập ([before_after.md](before_after.md)), auto v2 tốt lên ở 12/22 tập, không đổi (|ΔSSIM| ≤ 0,005) ở 4 và
kém đi ở 6.

## 3. Hạn chế còn lại (đều thấy ở lần test duy nhất, chưa sửa để không dò trên test)

1. **Văn bản có dòng chữ cách đều bị nhầm là mờ chuyển động.** Ngưỡng spot cepstrum hạ từ 3,6 xuống 3,0 để bắt mờ
   chuyển động 5 px (75,5 % → 100 % trên tune). Đổi lại, một số trang Jung có dòng chữ rất đều tạo chấm cepstrum giả,
   rồi Wiener với PSF sai phá hỏng ảnh. Ví dụ `rect_9`: SSIM 0,054 trong tập muối tiêu, và là ca tệ nhất của
   `combined` (hình [v2_ca_salt_pepper.png](../../figures/v2/v2_ca_salt_pepper.png)). Vì vậy muối tiêu 2 % giảm
   0,791 → 0,769 và muối tiêu 5 % giảm 0,762 → 0,703. Ngưỡng có nhiễu đạt balanced accuracy 0,97 trên tune nhưng
   chỉ 0,73 trên test.
2. **Ngưỡng giải chập Gaussian (0,028) dò trên OSR không chuyển tốt sang Jung.** Mờ Gaussian vừa giảm 0,863 → 0,837
   và nặng giảm 0,755 → 0,732, vì nhiều ảnh mờ không được giải chập.
3. **Mất nét nặng (r = 5) giảm 0,799 → 0,750.** Cổng độ sâu vòng xếp 37 % ảnh này vào loại Gaussian (độ sâu vòng của
   đĩa lớn nông hơn), nên dùng PSF sai.
4. **JPEG nặng (Q = 10) giảm 0,700 → 0,628.** Lưới khối 8×8 tuần hoàn tạo chấm cepstrum giả (cùng cơ chế với mục 1),
   nên 39/87 ảnh (45 %) bị báo nhầm là mờ chuyển động.
5. **Nhiễu rất nặng (σ = 30):** NLM đạt 0,827, auto v2 0,670, do làm trắng giấy khuếch đại nhiễu dư.
6. **Khử bóng trên Jung:** Water-Filling (output của tác giả) vẫn tốt nhất (SSIM 0,901, PSNR 23,38 dB); auto v2 0,838.
7. **Classical chậm đi** (2,36 → 3,92 s/ảnh DocUNet) vì bilateral d = 9 viết bằng numpy. Đây là đánh đổi lấy
   +3–7 dB khi có nhiễu.
8. **PSNR\* vẫn phạt chế độ scan/auto** vì làm trắng giấy là ánh xạ tông phi tuyến so với GT giấy xám, nên các bảng
   dùng SSIM làm chỉ số chính.

Hướng sửa cho vòng sau (phải dò trên tune rồi mới test lại): kiểm tra độ dài vệt rung ước lượng có trùng khoảng cách
dòng chữ (từ profile chiếu ngang) hoặc chu kỳ khối JPEG 8 px hay không trước khi nhận mờ chuyển động; ước lượng σ PSF Gaussian thay vì dùng ngưỡng
hành động cố định; thêm ảnh Jung-like vào tập tune.

## 4. Trả lời câu hỏi "tại sao dùng hệ thống này?"

- **Không thắng mọi phương pháp chuyên biệt ở từng nhiệm vụ.** Trên DocUNet toàn tập, UVDoc riêng vẫn có LD tốt hơn;
  Water-Filling khử bóng trên Jung tốt hơn; NLM tốt hơn ở nhiễu σ = 30.
- **Ưu thế là độ ổn định khi không biết trước ảnh bị gì:** thứ hạng trung bình tốt nhất trên 10 tập (3,80), là phương
  pháp duy nhất làm ảnh tốt lên nhiều hơn làm hỏng (50,4 % / 40,4 %, so với 15 % / 77–79 % của NLM và pipeline đơn
  giản), và tốt nhất trên ảnh có nhiều suy giảm cùng lúc (`combined` 0,651).
- **Gộp hình học với phục hồi cho kết quả đọc được tốt hơn từng phần riêng.** OCR của auto v2 tốt hơn UVDoc chạy riêng
  (CER trung vị 0,193 so với 0,253), và trên nửa DocUNet giữ lại thì LD ngang UVDoc (7,90 so với 8,04, chênh dưới mức
  nhiễu đo 0,3).
- Chạy trên CPU (1,2 s/ảnh), không cần huấn luyện; mọi quyết định có lý do đo được (ghi trong metadata `auto`).

## 5. Hình và cách chạy lại

- Hình: [v2_truoc_sau.png](../../figures/v2/v2_truoc_sau.png) (SSIM 10 tập, mũi tên v1 → v2),
  [v2_theo_muc_do.png](../../figures/v2/v2_theo_muc_do.png) (nhẹ/vừa/nặng), 6 hình `v2_ca_*.png` (ca tốt nhất / trung
  vị / tệ nhất chọn tự động theo ΔSSIM, có vùng phóng to ×3, chỉ số và quyết định chẩn đoán), ghi chú từng ca:
  [truc_quan.md](../../figures/v2/truc_quan.md).
- Lệnh:

```bash
python -m scripts.make_test_sets --root data/tune/osr_synth --seed 1   # tập tune (cần data/tune/osr_synth/clean = GT OSR dạng PNG)
python -m scripts.make_test_sets                                       # thêm tập *_light / *_heavy vào data/test
python -m scripts.tune_auto --test data/test                           # ngưỡng chẩn đoán
git worktree add --detach outputs/v1_code v1-truoc-cai-tien            # mã v1 để chạy lại
python -m scripts.report_experiments compare-run --label v1 --code-root outputs/v1_code
python -m scripts.report_experiments compare-run --label v2
python -m scripts.report_experiments diagnosis --label v1 --code-root outputs/v1_code
python -m scripts.report_experiments diagnosis
python -m scripts.report_experiments compare-tables
python -m scripts.report_ch5_figures
```

Các script dò tham số v2 (chỉ chạy trên tune): [scripts/tune_v2/](../../../scripts/tune_v2/README.md).
