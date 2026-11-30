# Khử bóng: kiểm tra chéo tập dữ liệu (cross-dataset), trình bày theo FSENet/SD7K

**Tham khảo:** Li, Chen, Pun, Cun. *High-Resolution Document Shadow Removal via A Large-Scale
Real-World Dataset and A Frequency-Aware Shadow Erasing Net* (ICCV 2023),
<https://cxh-research.github.io/DocShadow-SD7K/>.

## Lấy gì từ FSENet

| FSENet (học sâu) | Project (cổ điển, không cần train) |
|---|---|
| Tách ảnh bằng tháp Laplacian. Dải thấp mang chiếu sáng và màu, dải cao mang chi tiết. | `frequency_shadow_removal` cũng dùng tháp Laplacian (`cv2.pyrDown/pyrUp`). |
| Dải thấp: mạng transformer khử bóng và chỉnh màu ở độ phân giải thấp. | Dải thấp: ước lượng nền giấy B (giãn nở + trung vị) ở độ phân giải 1/2^L. |
| Dải cao: mạng phục hồi chi tiết (TRM) ở độ phân giải gốc. | Dải cao: nhân cùng hệ số g = P/B để nét chữ trong vùng bóng lấy lại tương phản. |
| Output giữ màu giấy thật của GT. | Màu giấy đích P là phân vị cao của B (giấy ở vùng sáng), không ép nền về 255. |
| Đánh giá bằng RMSE (0–255), PSNR, SSIM trên RGB; bảng theo từng tập; hình Input / phương pháp / Target. | `scripts/shadow_benchmark.py` dùng cùng ba chỉ số, cùng kiểu bảng và hình. Hình có thêm khung phóng to. |

Có hai ý tưởng đã thử trên OSR nhưng **không giữ lại**, vì cả hai đều làm kết quả kém đi hoặc không đổi:
- Giảm biên độ dải cao tại biên bóng, nơi gradient của log B lớn. PSNR bù sáng giảm từ 24.35 xuống 21.85 dB.
- Nội suy hệ số g bằng guided filter. Kết quả không đổi, vì g vốn đã trơn.

## Protocol

- **Tập dò tham số:** OSR (237 cặp, `data/tune/shadow_osr`). Lưới và kết quả nằm trong
  `osr_shadow_tuning.csv`. `frequency` được chọn theo PSNR thô, cho ra levels=1, kernel_ratio=0.08,
  dilate_size=3, paper_percentile=80.
- **Tập kiểm tra chưa từng thấy:** Jung (87 cặp) và RDD test (545 cặp, CVPR 2023, chụp bằng điện thoại,
  có cả ảnh màu và tạp chí). Mỗi tập chỉ chạy **một lần** với tham số đã dò trên OSR.
- **Kligler** (300 cặp) đã có sẵn trong config. Bản Kaggle đã bị gỡ, bản Baidu Pan cần tải tay (xem
  `data/test/README.md`). Khi đặt dữ liệu vào `data/test/shadow_kligler/`, chạy lại lệnh dưới đây thì
  bảng sẽ có thêm cột Kligler.
- **Chỉ số:** giống `infer.py` của SD7K. RMSE thang 0–255, PSNR, SSIM, tính trên ảnh RGB nguyên kích thước
  và lấy trung bình từng ảnh. SSIM dùng cửa sổ Gaussian σ = 1,5 của `src/metrics.py`, không dùng
  torchmetrics, nên có thể lệch nhẹ ở chữ số thứ ba.

## Kết quả

| Phương pháp | OSR (tune, 237) RMSE↓ | PSNR↑ | SSIM↑ | Jung (test, 87) RMSE↓ | PSNR↑ | SSIM↑ | RDD (test, 545) RMSE↓ | PSNR↑ | SSIM↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 38.00 | 17.14 | 0.907 | 47.75 | 14.87 | 0.879 | 50.44 | 16.17 | 0.832 |
| Water-Filling (ACCV'18) | – | – | – | **17.64** | **23.38** | **0.901** | – | – | – |
| divide (default) | 60.62 | 12.64 | 0.882 | 33.65 | 17.94 | 0.870 | 67.31 | 12.37 | 0.791 |
| homomorphic (OSR-tuned) | 58.55 | 12.90 | 0.886 | 27.80 | 19.61 | 0.879 | 43.49 | 15.72 | 0.842 |
| divide (OSR-tuned) | 63.40 | 12.22 | 0.884 | 36.07 | 17.33 | 0.874 | 70.87 | 11.90 | 0.793 |
| frequency L=0 (ablation) | 25.63 | 20.41 | **0.934** | 31.43 | 18.79 | 0.891 | 21.86 | 22.82 | 0.894 |
| **frequency (ours, OSR-tuned)** | **25.53** | **20.44** | **0.934** | 30.70 | 18.99 | 0.893 | **21.26** | **22.93** | **0.895** |

Water-Filling dùng output gốc của tác giả, nên chỉ có trên Jung. Số liệu từng ảnh nằm trong
`shadow_benchmark.csv`.

**Số do các bài khác báo cáo, không đo lại.** Các số này dùng protocol và độ phân giải khác, và đều là
mạng học sâu có huấn luyện, nên chỉ để định vị kết quả của project:

| Phương pháp | Dữ liệu train | Kligler PSNR/SSIM | Jung PSNR/SSIM | OSR PSNR/SSIM | RDD PSNR/SSIM |
|---|---|---|---|---|---|
| FSENet (ICCV'23) | theo bài (512 px) | 28.98 / 0.93 | 23.60 / 0.85 | – | – |
| BGShadowNet (CVPR'23) | RDD train | 29.17 / 0.948 | – | – | 37.58 / 0.983 |
| DocRes (CVPR'24) | dữ liệu riêng | 27.14 / 0.900 | 23.02 / 0.908 | 21.64 / 0.937 | – |

Nguồn: bảng tổng hợp trong ZZZHANG-jx/Recommendations-Document-Image-Processing.

## Hình so sánh

Các cột lần lượt là Input, các phương pháp, Target. Khung đỏ đánh dấu vùng có chênh lệch input–GT
lớn nhất, hàng dưới mỗi ảnh là vùng đó phóng to. Ảnh mẫu lấy ở phân vị 25/50/75% PSNR của
`frequency`, không chọn tay.

Hình một ảnh theo bố cục Fig. 6 của FSENet, tạo bằng `scripts/shadow_figure.py`. Các cột: Input | output
gốc của các thuật toán đã công bố (Bako, Kligler, Water-Filling) | project | Target. Dưới mỗi ảnh có hai
vùng phóng to đỏ/xanh, kèm PSNR/SSIM:

- Jung rect_71.jpg: ![Jung rect_71](../figures/shadow_example_jung_rect_71.jpg)

Hình nhiều ảnh:

- RDD: ![RDD](../figures/shadow_benchmark_rdd.jpg)
- Jung: ![Jung](../figures/shadow_benchmark_jung.jpg)
- OSR: ![OSR](../figures/shadow_benchmark_osr.jpg)

## Nhận xét

- **Tổng quát hóa tốt trên RDD, tập chưa từng thấy.** `frequency` đạt 22.93 dB, so với 16.17 dB của
  ảnh gốc và 12.37 dB của `divide` mặc định. RMSE giảm từ 50.4 xuống 21.3. Trước đây mọi phương pháp
  của project đều có PSNR thấp hơn ảnh gốc trên RDD và OSR, vì chúng ép nền về trắng trong khi GT
  chụp bằng máy ảnh có nền xám hoặc màu.
- **Phần lớn cải thiện đến từ màu giấy đích, không phải từ tháp.** Hàng ablation L=0 (không dùng tháp)
  chỉ kém L=1 khoảng 0.1–0.2 dB. Tháp 1 tầng chủ yếu giúp **nhanh hơn**: đo riêng bước khử bóng trên
  ảnh 2560×1920 (một tiến trình), `divide` mất 0.54 s còn `frequency` L=1 mất 0.23 s. Từ 2 tầng trở lên,
  PSNR bù sáng trên OSR giảm khoảng 0.3 dB vì nền ước lượng bị nhòe ở biên bóng.
- **Trên Jung, cải thiện ít hơn** (17.94 → 18.99 dB). Vẫn kém `homomorphic` (19.61) và còn xa
  Water-Filling (23.38). GT của Jung là ảnh scanner nên có độ sáng khác ảnh chụp. Phân vị 80 dò trên
  OSR (nền xám) cho output tối hơn mức GT Jung cần.
- **Hạn chế thấy rõ trong hình:** cả `divide` lẫn `frequency` làm **bạc màu các vùng ảnh hoặc hình tối
  lớn**, như ảnh y khoa trong Jung và ảnh món ăn trong RDD. Bộ ước lượng nền coi vùng tối rộng là bóng.
  Ở vùng bóng rất đậm, hệ số g lớn nên nhiễu cũng bị khuếch đại. FSENet và các mạng học sâu xử lý
  được trường hợp này nhờ học ngữ nghĩa, còn phương pháp cổ điển thì không.
- So với các mạng học sâu (bảng tham khảo), project kém khoảng 1–5 dB tùy tập, nhưng chạy trên CPU,
  không cần dữ liệu train và không cần GPU.

## Tái lập

```bash
python -m scripts.tune_shadow          # dò trên OSR, ~18 phút với 16 luồng
python -m scripts.shadow_benchmark     # ~12 phút; ghi shadow_benchmark.{csv,md} và report/figures/shadow_benchmark_*.jpg
```
