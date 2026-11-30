# Nắn tài liệu trên benchmark DocUNet (CVPR 2018)

**Dữ liệu:** 130 ảnh chụp điện thoại của 65 tài liệu bị cong, gấp, vò (`crop/`), GT là bản
scan phẳng (`scan/`). Nguồn: <https://www3.cs.stonybrook.edu/~cvl/docunet.html>. Đặt tại
`data/public/docunet` (không commit); `data/test/warp_docunet/{input,target}` là symlink.
Một bản scan ứng với hai ảnh chụp: `input/<k>_<m> copy.png` ↔ `target/<k>.png`.

**Protocol:** `evalScript.m` của UVDoc (MS-SSIM, LD bằng SIFT-flow, AD) chạy bằng Octave 7.3
trong Docker thay cho MATLAB. Có bốn chỗ phải thay để chạy được trên Octave, nằm trong
`scripts/docunet/`:
- `ssim.m`: Octave không có. Viết lại theo mặc định của MATLAB (Gaussian σ = 1.5, cửa sổ 11×11, đệm replicate).
- `imresize.m`: Octave không khử răng cưa khi thu nhỏ. Viết lại theo thuật toán của MATLAB.
- `imgradient.m`: Octave đệm biên bằng 0, MATLAB dùng replicate.
- `lsqr.m`: Octave không có; với 4 ẩn số thì tương đương `A\B`.

Ngoài ra `imfilter` của Octave không nhận mảng 128 kênh, nên phải lọc từng kênh.

**Kiểm chứng protocol:** chấm output UVDoc mà tác giả công bố (128 ảnh, thiếu cặp 64):

| | MS-SSIM | LD | AD |
|---|---:|---:|---:|
| Bài báo UVDoc (MATLAB) | 0.544 | 6.83 | 0.315 |
| Đo lại bằng Octave | 0.559 | 6.90 | 0.294 |

Số không khớp tuyệt đối như với Jung: MS-SSIM cao hơn 0.015, LD cao hơn 0.07, AD thấp hơn 0.02.
SIFT-flow tất định (chạy lại cho đúng từng chữ số). Vì vậy chỉ so các phương pháp
**đo cùng pipeline này** với nhau, không so trực tiếp với số MATLAB trong bài báo khác.

**Độ nhạy của LD:** output UVDoc chạy qua wrapper của project lệch bản công bố tối đa 2 mức
xám/pixel (trung bình 0.4), nhưng LD là 6.62 so với 6.90. Chênh lệch LD dưới khoảng 0.3 không có ý nghĩa.

## Kết quả (128 ảnh chung)

| Cấu hình | MS-SSIM ↑ | LD ↓ | AD ↓ |
|---|---:|---:|---:|
| Ảnh gốc (không nắn) | 0.250 | 20.61 | 0.984 |
| `classical_geometry`: phối cảnh + chỉnh nghiêng + `dewarp_classic` | 0.339 | 17.01 | 0.865 |
| `scan_geometry`: tách giấy + UVDoc có điều kiện + đường kẻ | 0.380 | 15.04 | 0.726 |
| `scan_full`: chế độ scan đầy đủ (Magic Color) | 0.392 | 15.29 | 0.698 |
| `uvdoc`: chỉ UVDoc, qua wrapper của project | **0.559** | **6.62** | **0.294** |
| Output UVDoc công bố | 0.559 | 6.90 | 0.294 |

Tham khảo số MATLAB trong bài UVDoc (không cùng pipeline đo): DewarpNet 0.472 / 8.38,
DocTr 0.509 / 7.78, DocGeoNet 0.504 / 7.70.

Chi tiết từng ảnh: `report/tables/docunet/<cấu hình>.csv`; `summary_128.csv`.

## Nhận xét

- Phương pháp cổ điển cải thiện so với ảnh gốc (LD 20.6 → 17.0) nhưng còn rất xa các mạng
  học sâu. Phối cảnh chỉ sửa được biến dạng toàn cục; nếp gấp và vết vò cần trường biến
  dạng cục bộ. Quan sát bằng mắt, `dewarp_classic` đôi khi làm dòng chữ gợn sóng thêm.
- **Chế độ scan kém hơn chính UVDoc chạy riêng (LD 15.0 so với 6.6)**, dù có dùng UVDoc bên trong.
  Tách theo nhánh xử lý (LD scan / LD nếu chỉ dùng UVDoc):

  | Nhánh trong `rectify_paper` | Số ảnh | LD scan | LD UVDoc |
  |---|---:|---:|---:|
  | Không tìm thấy giấy, trả nguyên ảnh | 14 | 22.1 | 6.6 |
  | Kiểm tra độ cong dòng chữ từ chối UVDoc, chỉ nắn theo đường bao | 51 | 17.9 | 8.0 |
  | Có nhận UVDoc (chạy trên ảnh cắt theo mặt nạ rồi ép tỉ lệ khung) | 65 | 11.5 | 6.7 |

  Pipeline scan được thiết kế cho ảnh thật của người dùng: tờ giấy nằm giữa nền rối và có
  giấy khác chen vào. Ảnh crop của DocUNet đã cắt sát tờ giấy, nên bước tách giấy dễ thất bại.
- Magic Color tăng nhẹ MS-SSIM/AD vì nền trắng giống bản scan, nhưng không đổi hình học.

## Tái lập

```bash
bash scripts/docunet/setup.sh                        # build Docker Octave, vá và biên dịch SIFT-flow
python -m scripts.predict_docunet                    # ghi outputs/docunet/<cấu hình>/<k>_<m>.png
python scripts/eval_docunet.py outputs/docunet/uvdoc --output report/tables/docunet/uvdoc.csv
```
