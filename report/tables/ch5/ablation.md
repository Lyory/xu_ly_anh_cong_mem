# Ablation trên tập suy giảm kết hợp (bóng + mờ + nhiễu σ=10, 87 ảnh)

Δ so với cấu hình đầy đủ cùng chế độ. Ba cột cuối: PSNR* theo loại mờ có trong ảnh.

| config | psnr_star | ssim | Δpsnr_star | Δssim | psnr_star_motion_blur | psnr_star_defocus_blur | psnr_star_gaussian_blur | seconds |
|---|---|---|---|---|---|---|---|---|
| input | 15.31 | 0.353 | – | – | 14.92 | 16.05 | 15.06 | 0.00 |
| auto (đầy đủ) | 18.04 | 0.358 | 0.00 | 0.000 | 17.14 | 18.80 | 18.18 | 3.22 |
| auto − khử nhiễu | 17.35 | 0.243 | -0.69 | -0.115 | 16.45 | 18.05 | 17.54 | 2.99 |
| auto − giải chập/làm nét | 18.77 | 0.415 | 0.73 | 0.058 | 17.95 | 19.50 | 18.85 | 2.72 |
| auto − làm trắng giấy | 15.25 | 0.373 | -2.79 | 0.016 | 14.82 | 15.98 | 15.04 | 2.54 |
| auto, làm trắng giấy trước (thứ tự cổ điển) | 17.85 | 0.311 | -0.19 | -0.046 | 16.96 | 18.61 | 17.99 | 3.05 |
| auto, giải chập trước khử nhiễu | 18.00 | 0.341 | -0.04 | -0.017 | 17.10 | 18.75 | 18.14 | 3.06 |
| classical (đầy đủ) | 19.51 | 0.466 | 0.00 | 0.000 | 19.00 | 19.78 | 19.71 | 4.08 |
| classical − khử bóng | 15.54 | 0.558 | -3.97 | 0.092 | 15.14 | 16.29 | 15.28 | 3.82 |
| classical − khử nhiễu | 18.01 | 0.232 | -1.50 | -0.234 | 17.65 | 18.20 | 18.15 | 2.90 |
| classical − làm nét | 20.19 | 0.548 | 0.68 | 0.082 | 19.75 | 20.38 | 20.39 | 3.54 |
| classical − nắn dòng chữ | 19.50 | 0.463 | -0.01 | -0.003 | 18.96 | 19.78 | 19.72 | 3.11 |
| classical, khử bóng frequency | 19.88 | 0.527 | 0.37 | 0.061 | 19.42 | 20.12 | 20.06 | 3.80 |
| classical, làm nét trước khử nhiễu | 18.95 | 0.374 | -0.56 | -0.092 | 18.49 | 19.21 | 19.12 | 3.80 |
