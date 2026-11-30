# Dữ liệu test

Mỗi thư mục chứa đúng một loại suy giảm. Thư mục có GT gồm `input/` và `target/`,
cặp ảnh trùng tên. Chạy đánh giá cho một loại:

```bash
python -m scripts.evaluate --input data/test/<loại>/input --target data/test/<loại>/target \
  --output report/tables/<loại>.csv
```

| Thư mục | Nội dung | Nguồn |
|---|---|---|
| `clean/` | 87 ảnh sạch (PNG), dùng làm GT cho các tập tổng hợp | GT của Jung (ACCV 2018) |
| `gaussian_noise/` | Nhiễu Gaussian σ = 15 | tổng hợp từ `clean/` |
| `salt_pepper/` | Nhiễu muối tiêu 2 % | tổng hợp từ `clean/` |
| `jpeg/` | Nén JPEG chất lượng 30 | tổng hợp từ `clean/` |
| `gaussian_blur/` | Mờ Gaussian σ = 1.5, nhân 7 | tổng hợp từ `clean/` |
| `motion_blur/` | Mờ chuyển động dài 9 px, góc ngẫu nhiên | tổng hợp từ `clean/` |
| `defocus_blur/` | Mờ mất nét, đĩa bán kính 3 | tổng hợp từ `clean/` |
| `shadow_synthetic/` | Bóng tổng hợp (`add_shadow`) | tổng hợp từ `clean/` |
| `warp/` | Cong giấy (`add_warp`, strength .07); có thêm `bmap/` | tổng hợp từ `clean/` |
| `shadow_jung/` | 87 ảnh bóng thật, GT căn pixel | symlink tới `data/public/jung/PSNR` |
| `shadow_rdd/` | 545 ảnh bóng thật (phần test của RDD, CVPR 2023), 512×683, GT căn pixel | symlink tới `data/public/rdd/test/{img,gt}` |
| `shadow_kligler/` | 300 ảnh bóng thật (Kligler, CVPR 2018), **cần tải tay** (xem dưới) | `input/` và `target/` cùng tên file |
| `warp_docunet/` | 130 ảnh cong/gấp/vò thật (DocUNet). Tên **không** trùng: `input/<k>_<m> copy.png` ↔ `target/<k>.png`; chấm bằng `scripts/eval_docunet.py` | symlink tới `data/public/docunet` |

- Ảnh cá nhân không có GT vẫn để ở `data/real_test/`.
- Tập dùng để **dò tham số** nằm riêng ở `data/tune/` (hiện có `shadow_osr/`, 237 cặp
  OSR). Không dò tham số trên các thư mục trong `data/test/`.
- Mỗi tập tổng hợp có `manifest.json` ghi tham số và seed, `target` là symlink tới
  `../clean`. Tạo lại bằng cách xóa thư mục cần tạo lại rồi chạy
  `python -m scripts.make_test_sets` (thư mục đã có sẽ được bỏ qua).
- **Kiểm tra chéo tập dữ liệu (khử bóng):** tham số chỉ được dò trên OSR (`data/tune/shadow_osr`), rồi chạy
  đúng một lần trên `shadow_jung`, `shadow_rdd`, `shadow_kligler`. Chạy `python -m scripts.shadow_benchmark`.
  Tập nào chưa có trên máy sẽ được bỏ qua.
- **Tải RDD:** thư mục Google Drive trong <https://github.com/hyyh1314/RDD>. Chỉ cần `test/img` và `test/gt`, khoảng 370 MB:
  `gdown "https://drive.google.com/drive/folders/1nS-p9qKCsFjOFyzq5q2m-Dq-PJVmLfNc"`, đặt vào `data/public/rdd/test/`.
- **Tải Kligler:** bản Kaggle đã bị gỡ (404). Bản còn lại nằm trên Baidu Pan
  (<https://pan.baidu.com/s/17s0aD6Aqq9lFI_TTH5PJVg?pwd=3slt>, theo danh sách của
  ZZZHANG-jx/Recommendations-Document-Image-Processing) và cần tài khoản Baidu. Sau khi tải, đặt ảnh có bóng vào
  `data/test/shadow_kligler/input/` và ảnh không bóng vào `target/`, hai ảnh cùng cặp phải trùng tên file.
  Nếu bản tải dùng hậu tố `_in`/`_gt` như DocRes thì đổi tên trước khi đặt vào.
- `clean/` lấy từ GT của Jung, nên các tập tổng hợp có cùng tài liệu với `shadow_jung/`.
  Hai nhóm đo những loại suy giảm khác nhau nên việc này không làm lộ kết quả, nhưng
  không nên coi chúng là các tài liệu độc lập.
