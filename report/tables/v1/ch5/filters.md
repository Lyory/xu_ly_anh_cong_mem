# So sánh bộ lọc khử nhiễu trên cùng ảnh nhiễu (87 ảnh Jung mỗi tập)

edge_f1: F1 biên Canny so với GT (dung sai 1 px), đo bảo toàn biên. residual_sigma: σ nhiễu Immerkær ước lượng trên ảnh ra (GT sạch ≈ giá trị hàng clean). ms: thời gian lọc một ảnh 615×452, đo khi 16 tiến trình chạy song song (chỉ để so sánh tương đối).

| dataset | filter | psnr | ssim | edge_f1 | residual_sigma | ms |
|---|---|---|---|---|---|---|
| gaussian_noise | none | 24.80 | 0.501 | 0.807 | 8.885 | 0.008 |
| gaussian_noise | mean | 26.98 | 0.756 | 0.951 | 0.824 | 271.269 |
| gaussian_noise | gaussian | 28.45 | 0.767 | 0.966 | 0.904 | 178.432 |
| gaussian_noise | median | 26.55 | 0.704 | 0.954 | 1.568 | 526.620 |
| gaussian_noise | bilateral | 29.66 | 0.746 | 0.973 | 3.757 | 1219.729 |
| gaussian_noise | nlm | 31.22 | 0.912 | 0.916 | 0.955 | 4014.460 |
| gaussian_noise | wiener | 29.46 | 0.804 | 0.967 | 1.076 | 773.552 |
| gaussian_noise | clean (GT) | – | 1.000 | 1.000 | 0.766 | 0.000 |
| salt_pepper | none | 21.37 | 0.652 | 0.790 | 1.559 | 0.007 |
| salt_pepper | mean | 25.95 | 0.726 | 0.821 | 0.622 | 305.960 |
| salt_pepper | gaussian | 26.77 | 0.757 | 0.791 | 0.483 | 177.494 |
| salt_pepper | median | 28.15 | 0.893 | 0.957 | 0.396 | 308.011 |
| salt_pepper | bilateral | 21.33 | 0.647 | 0.791 | 0.938 | 1300.099 |
| salt_pepper | nlm | 21.27 | 0.644 | 0.774 | 0.749 | 3989.272 |
| salt_pepper | wiener | 21.88 | 0.634 | 0.782 | 0.398 | 821.247 |
| salt_pepper | clean (GT) | – | 1.000 | 1.000 | 0.766 | 0.000 |
| jpeg | none | 31.12 | 0.930 | 0.959 | 0.524 | 0.042 |
| jpeg | mean | 27.85 | 0.878 | 0.947 | 0.177 | 260.594 |
| jpeg | gaussian | 29.56 | 0.913 | 0.963 | 0.203 | 149.736 |
| jpeg | median | 27.92 | 0.883 | 0.955 | 0.356 | 225.121 |
| jpeg | bilateral | 31.79 | 0.942 | 0.970 | 0.338 | 950.274 |
| jpeg | nlm | 30.00 | 0.900 | 0.884 | 0.315 | 2792.518 |
| jpeg | wiener | 31.18 | 0.929 | 0.964 | 0.267 | 522.068 |
| jpeg | clean (GT) | – | 1.000 | 1.000 | 0.766 | 0.000 |
