# Ablation trên tập suy giảm kết hợp (bóng + mờ + nhiễu σ=10, 87 ảnh)

Δ so với cấu hình đầy đủ cùng chế độ. Ba cột cuối: PSNR* theo loại mờ có trong ảnh.

| config | psnr_star | ssim | Δpsnr_star | Δssim | psnr_star_motion_blur | psnr_star_defocus_blur | psnr_star_gaussian_blur | seconds |
|---|---|---|---|---|---|---|---|---|
| input | 15.31 | 0.353 | – | – | 14.92 | 16.05 | 15.06 | 0.00 |
| auto (đầy đủ) | 19.69 | 0.651 | 0.00 | 0.000 | 19.02 | 20.81 | 19.38 | 3.85 |
| auto − khử nhiễu | 19.03 | 0.432 | -0.67 | -0.219 | 17.95 | 20.30 | 18.90 | 1.82 |
| auto − giải chập/làm nét | 19.55 | 0.630 | -0.14 | -0.021 | 18.82 | 20.39 | 19.50 | 3.39 |
| auto − làm trắng giấy | 15.52 | 0.559 | -4.18 | -0.092 | 15.20 | 16.34 | 15.14 | 3.57 |
| auto, làm trắng giấy trước (thứ tự cổ điển) | 19.43 | 0.574 | -0.27 | -0.077 | 18.52 | 20.64 | 19.22 | 4.05 |
| auto, giải chập trước khử nhiễu | 19.75 | 0.657 | 0.05 | 0.007 | 19.07 | 20.87 | 19.43 | 4.01 |
| classical (đầy đủ) | 19.92 | 0.535 | 0.00 | 0.000 | 19.57 | 20.15 | 20.03 | 4.96 |
| classical − khử bóng | 15.48 | 0.546 | -4.44 | 0.012 | 15.13 | 16.22 | 15.21 | 4.54 |
| classical − khử nhiễu | 18.01 | 0.232 | -1.91 | -0.303 | 17.65 | 18.20 | 18.15 | 1.22 |
| classical − làm nét | 20.37 | 0.597 | 0.45 | 0.062 | 20.04 | 20.54 | 20.51 | 4.30 |
| classical − nắn dòng chữ | 19.96 | 0.540 | 0.03 | 0.005 | 19.59 | 20.21 | 20.05 | 3.62 |
| classical, khử bóng frequency | 20.06 | 0.550 | 0.14 | 0.015 | 19.79 | 20.25 | 20.13 | 4.22 |
| classical, làm nét trước khử nhiễu | 19.93 | 0.540 | 0.01 | 0.005 | 19.60 | 20.17 | 20.02 | 4.22 |
