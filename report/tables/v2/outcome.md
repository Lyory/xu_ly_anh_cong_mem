# Tỉ lệ ảnh được cải thiện / không đổi / bị suy giảm sau xử lý

So với ảnh vào theo SSIM từng ảnh: cải thiện nếu ΔSSIM > 0,01, suy giảm nếu ΔSSIM < −0,01.

## Gộp mọi tập test có GT (2372 ảnh)

| Phương pháp | Cải thiện % | Không đổi % | Suy giảm % | ΔSSIM trung vị |
|---|---:|---:|---:|---:|
| classical v1 | 23.1 | 15.1 | 61.8 | -0.021 |
| scan v1 | 18.7 | 13.3 | 68.0 | -0.036 |
| auto v1 | 40.6 | 5.5 | 53.8 | -0.021 |
| NLM (OpenCV h=10) | 15.0 | 7.6 | 77.4 | -0.057 |
| Trung vị 3×3 | 24.0 | 20.3 | 55.7 | -0.014 |
| Unsharp (a=0,6) | 22.2 | 22.3 | 55.6 | -0.017 |
| Pipeline đơn giản (NLM + unsharp) | 15.1 | 6.1 | 78.8 | -0.050 |
| classical v2 | 28.7 | 13.2 | 58.2 | -0.019 |
| scan v2 | 18.7 | 13.3 | 68.0 | -0.036 |
| auto v2 | 50.4 | 9.2 | 40.4 | +0.011 |

## Theo từng tập

| Tập | Phương pháp | Cải thiện % | Không đổi % | Suy giảm % | ΔSSIM trung vị |
|---|---|---:|---:|---:|---:|
| gaussian_noise | classical v1 | 97.7 | 0.0 | 2.3 | +0.096 |
| gaussian_noise | scan v1 | 0.0 | 0.0 | 100.0 | -0.117 |
| gaussian_noise | auto v1 | 79.3 | 3.4 | 17.2 | +0.097 |
| gaussian_noise | NLM (OpenCV h=10) | 100.0 | 0.0 | 0.0 | +0.344 |
| gaussian_noise | Trung vị 3×3 | 100.0 | 0.0 | 0.0 | +0.188 |
| gaussian_noise | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.107 |
| gaussian_noise | Pipeline đơn giản (NLM + unsharp) | 100.0 | 0.0 | 0.0 | +0.344 |
| gaussian_noise | classical v2 | 94.3 | 2.3 | 3.4 | +0.287 |
| gaussian_noise | scan v2 | 0.0 | 0.0 | 100.0 | -0.117 |
| gaussian_noise | auto v2 | 97.7 | 0.0 | 2.3 | +0.338 |
| salt_pepper | classical v1 | 0.0 | 4.6 | 95.4 | -0.049 |
| salt_pepper | scan v1 | 0.0 | 12.6 | 87.4 | -0.034 |
| salt_pepper | auto v1 | 75.9 | 4.6 | 19.5 | +0.159 |
| salt_pepper | NLM (OpenCV h=10) | 14.9 | 5.7 | 79.3 | -0.052 |
| salt_pepper | Trung vị 3×3 | 100.0 | 0.0 | 0.0 | +0.226 |
| salt_pepper | Unsharp (a=0,6) | 0.0 | 72.4 | 27.6 | -0.009 |
| salt_pepper | Pipeline đơn giản (NLM + unsharp) | 6.9 | 13.8 | 79.3 | -0.041 |
| salt_pepper | classical v2 | 0.0 | 8.0 | 92.0 | -0.049 |
| salt_pepper | scan v2 | 0.0 | 12.6 | 87.4 | -0.034 |
| salt_pepper | auto v2 | 74.7 | 5.7 | 19.5 | +0.168 |
| jpeg | classical v1 | 0.0 | 0.0 | 100.0 | -0.044 |
| jpeg | scan v1 | 0.0 | 0.0 | 100.0 | -0.054 |
| jpeg | auto v1 | 0.0 | 0.0 | 100.0 | -0.061 |
| jpeg | NLM (OpenCV h=10) | 0.0 | 6.9 | 93.1 | -0.096 |
| jpeg | Trung vị 3×3 | 0.0 | 2.3 | 97.7 | -0.049 |
| jpeg | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.036 |
| jpeg | Pipeline đơn giản (NLM + unsharp) | 0.0 | 3.4 | 96.6 | -0.078 |
| jpeg | classical v2 | 0.0 | 0.0 | 100.0 | -0.068 |
| jpeg | scan v2 | 0.0 | 0.0 | 100.0 | -0.054 |
| jpeg | auto v2 | 0.0 | 0.0 | 100.0 | -0.034 |
| gaussian_blur | classical v1 | 21.8 | 49.4 | 28.7 | -0.001 |
| gaussian_blur | scan v1 | 78.2 | 13.8 | 8.0 | +0.028 |
| gaussian_blur | auto v1 | 87.4 | 6.9 | 5.7 | +0.058 |
| gaussian_blur | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.133 |
| gaussian_blur | Trung vị 3×3 | 0.0 | 19.5 | 80.5 | -0.015 |
| gaussian_blur | Unsharp (a=0,6) | 93.1 | 6.9 | 0.0 | +0.023 |
| gaussian_blur | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.126 |
| gaussian_blur | classical v2 | 58.6 | 21.8 | 19.5 | +0.018 |
| gaussian_blur | scan v2 | 78.2 | 13.8 | 8.0 | +0.028 |
| gaussian_blur | auto v2 | 71.3 | 17.2 | 11.5 | +0.023 |
| motion_blur | classical v1 | 2.3 | 37.9 | 59.8 | -0.014 |
| motion_blur | scan v1 | 40.2 | 31.0 | 28.7 | +0.003 |
| motion_blur | auto v1 | 95.4 | 1.1 | 3.4 | +0.128 |
| motion_blur | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.094 |
| motion_blur | Trung vị 3×3 | 0.0 | 17.2 | 82.8 | -0.015 |
| motion_blur | Unsharp (a=0,6) | 60.9 | 39.1 | 0.0 | +0.012 |
| motion_blur | Pipeline đơn giản (NLM + unsharp) | 0.0 | 1.1 | 98.9 | -0.089 |
| motion_blur | classical v2 | 11.5 | 44.8 | 43.7 | -0.007 |
| motion_blur | scan v2 | 40.2 | 31.0 | 28.7 | +0.003 |
| motion_blur | auto v2 | 96.6 | 1.1 | 2.3 | +0.128 |
| defocus_blur | classical v1 | 20.7 | 51.7 | 27.6 | -0.001 |
| defocus_blur | scan v1 | 65.5 | 20.7 | 13.8 | +0.019 |
| defocus_blur | auto v1 | 86.2 | 9.2 | 4.6 | +0.090 |
| defocus_blur | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.105 |
| defocus_blur | Trung vị 3×3 | 0.0 | 69.0 | 31.0 | -0.008 |
| defocus_blur | Unsharp (a=0,6) | 49.4 | 50.6 | 0.0 | +0.010 |
| defocus_blur | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.100 |
| defocus_blur | classical v2 | 40.2 | 31.0 | 28.7 | +0.003 |
| defocus_blur | scan v2 | 65.5 | 20.7 | 13.8 | +0.019 |
| defocus_blur | auto v2 | 86.2 | 6.9 | 6.9 | +0.144 |
| shadow_synthetic | classical v1 | 55.2 | 9.2 | 35.6 | +0.019 |
| shadow_synthetic | scan v1 | 46.0 | 13.8 | 40.2 | +0.002 |
| shadow_synthetic | auto v1 | 47.1 | 13.8 | 39.1 | +0.004 |
| shadow_synthetic | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.176 |
| shadow_synthetic | Trung vị 3×3 | 0.0 | 0.0 | 100.0 | -0.107 |
| shadow_synthetic | Unsharp (a=0,6) | 55.2 | 42.5 | 2.3 | +0.011 |
| shadow_synthetic | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.156 |
| shadow_synthetic | classical v2 | 56.3 | 8.0 | 35.6 | +0.022 |
| shadow_synthetic | scan v2 | 46.0 | 13.8 | 40.2 | +0.002 |
| shadow_synthetic | auto v2 | 58.6 | 12.6 | 28.7 | +0.027 |
| combined | classical v1 | 96.6 | 2.3 | 1.1 | +0.116 |
| combined | scan v1 | 0.0 | 2.3 | 97.7 | -0.095 |
| combined | auto v1 | 27.6 | 0.0 | 72.4 | -0.090 |
| combined | NLM (OpenCV h=10) | 100.0 | 0.0 | 0.0 | +0.237 |
| combined | Trung vị 3×3 | 100.0 | 0.0 | 0.0 | +0.216 |
| combined | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.100 |
| combined | Pipeline đơn giản (NLM + unsharp) | 100.0 | 0.0 | 0.0 | +0.239 |
| combined | classical v2 | 89.7 | 3.4 | 6.9 | +0.196 |
| combined | scan v2 | 0.0 | 2.3 | 97.7 | -0.095 |
| combined | auto v2 | 83.9 | 6.9 | 9.2 | +0.350 |
| shadow_jung | classical v1 | 9.2 | 2.3 | 88.5 | -0.043 |
| shadow_jung | scan v1 | 3.4 | 5.7 | 90.8 | -0.057 |
| shadow_jung | auto v1 | 2.3 | 2.3 | 95.4 | -0.062 |
| shadow_jung | NLM (OpenCV h=10) | 2.3 | 17.2 | 80.5 | -0.067 |
| shadow_jung | Trung vị 3×3 | 4.6 | 2.3 | 93.1 | -0.061 |
| shadow_jung | Unsharp (a=0,6) | 0.0 | 1.1 | 98.9 | -0.029 |
| shadow_jung | Pipeline đơn giản (NLM + unsharp) | 1.1 | 13.8 | 85.1 | -0.055 |
| shadow_jung | classical v2 | 3.4 | 6.9 | 89.7 | -0.056 |
| shadow_jung | scan v2 | 3.4 | 5.7 | 90.8 | -0.057 |
| shadow_jung | auto v2 | 8.0 | 11.5 | 80.5 | -0.035 |
| shadow_jung | Water-Filling (tác giả) | 62.1 | 37.9 | 0.0 | +0.013 |
| shadow_rdd | classical v1 | 29.5 | 6.2 | 64.2 | -0.048 |
| shadow_rdd | scan v1 | 9.4 | 4.6 | 86.1 | -0.093 |
| shadow_rdd | auto v1 | 8.1 | 3.9 | 88.1 | -0.102 |
| shadow_rdd | NLM (OpenCV h=10) | 0.0 | 10.5 | 89.5 | -0.039 |
| shadow_rdd | Trung vị 3×3 | 0.0 | 9.9 | 90.1 | -0.041 |
| shadow_rdd | Unsharp (a=0,6) | 0.2 | 5.1 | 94.7 | -0.028 |
| shadow_rdd | Pipeline đơn giản (NLM + unsharp) | 0.0 | 4.4 | 95.6 | -0.041 |
| shadow_rdd | classical v2 | 21.1 | 7.9 | 71.0 | -0.065 |
| shadow_rdd | scan v2 | 9.4 | 4.6 | 86.1 | -0.093 |
| shadow_rdd | auto v2 | 15.0 | 8.1 | 76.9 | -0.076 |
| gaussian_noise_light | classical v1 | 74.7 | 4.6 | 20.7 | +0.053 |
| gaussian_noise_light | scan v1 | 12.6 | 9.2 | 78.2 | -0.039 |
| gaussian_noise_light | auto v1 | 1.1 | 3.4 | 95.4 | -0.088 |
| gaussian_noise_light | NLM (OpenCV h=10) | 43.7 | 17.2 | 39.1 | +0.005 |
| gaussian_noise_light | Trung vị 3×3 | 55.2 | 13.8 | 31.0 | +0.015 |
| gaussian_noise_light | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.133 |
| gaussian_noise_light | Pipeline đơn giản (NLM + unsharp) | 57.5 | 6.9 | 35.6 | +0.022 |
| gaussian_noise_light | classical v2 | 59.8 | 11.5 | 28.7 | +0.039 |
| gaussian_noise_light | scan v2 | 12.6 | 9.2 | 78.2 | -0.039 |
| gaussian_noise_light | auto v2 | 89.7 | 3.4 | 6.9 | +0.063 |
| gaussian_noise_heavy | classical v1 | 0.0 | 0.0 | 100.0 | -0.039 |
| gaussian_noise_heavy | scan v1 | 0.0 | 0.0 | 100.0 | -0.090 |
| gaussian_noise_heavy | auto v1 | 0.0 | 0.0 | 100.0 | -0.057 |
| gaussian_noise_heavy | NLM (OpenCV h=10) | 100.0 | 0.0 | 0.0 | +0.525 |
| gaussian_noise_heavy | Trung vị 3×3 | 100.0 | 0.0 | 0.0 | +0.178 |
| gaussian_noise_heavy | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.075 |
| gaussian_noise_heavy | Pipeline đơn giản (NLM + unsharp) | 100.0 | 0.0 | 0.0 | +0.493 |
| gaussian_noise_heavy | classical v2 | 83.9 | 12.6 | 3.4 | +0.318 |
| gaussian_noise_heavy | scan v2 | 0.0 | 0.0 | 100.0 | -0.090 |
| gaussian_noise_heavy | auto v2 | 98.9 | 0.0 | 1.1 | +0.417 |
| salt_pepper_light | classical v1 | 0.0 | 2.3 | 97.7 | -0.051 |
| salt_pepper_light | scan v1 | 0.0 | 0.0 | 100.0 | -0.055 |
| salt_pepper_light | auto v1 | 0.0 | 0.0 | 100.0 | -0.054 |
| salt_pepper_light | NLM (OpenCV h=10) | 0.0 | 11.5 | 88.5 | -0.092 |
| salt_pepper_light | Trung vị 3×3 | 93.1 | 5.7 | 1.1 | +0.081 |
| salt_pepper_light | Unsharp (a=0,6) | 0.0 | 9.2 | 90.8 | -0.016 |
| salt_pepper_light | Pipeline đơn giản (NLM + unsharp) | 0.0 | 4.6 | 95.4 | -0.077 |
| salt_pepper_light | classical v2 | 0.0 | 4.6 | 95.4 | -0.048 |
| salt_pepper_light | scan v2 | 0.0 | 0.0 | 100.0 | -0.055 |
| salt_pepper_light | auto v2 | 17.2 | 9.2 | 73.6 | -0.026 |
| salt_pepper_heavy | classical v1 | 0.0 | 0.0 | 100.0 | -0.026 |
| salt_pepper_heavy | scan v1 | 4.6 | 73.6 | 21.8 | -0.002 |
| salt_pepper_heavy | auto v1 | 82.8 | 13.8 | 3.4 | +0.411 |
| salt_pepper_heavy | NLM (OpenCV h=10) | 25.3 | 28.7 | 46.0 | -0.008 |
| salt_pepper_heavy | Trung vị 3×3 | 100.0 | 0.0 | 0.0 | +0.481 |
| salt_pepper_heavy | Unsharp (a=0,6) | 1.1 | 98.9 | 0.0 | +0.004 |
| salt_pepper_heavy | Pipeline đơn giản (NLM + unsharp) | 26.4 | 50.6 | 23.0 | -0.000 |
| salt_pepper_heavy | classical v2 | 0.0 | 0.0 | 100.0 | -0.025 |
| salt_pepper_heavy | scan v2 | 4.6 | 73.6 | 21.8 | -0.002 |
| salt_pepper_heavy | auto v2 | 74.7 | 16.1 | 9.2 | +0.406 |
| jpeg_light | classical v1 | 0.0 | 0.0 | 100.0 | -0.072 |
| jpeg_light | scan v1 | 0.0 | 0.0 | 100.0 | -0.090 |
| jpeg_light | auto v1 | 0.0 | 0.0 | 100.0 | -0.098 |
| jpeg_light | NLM (OpenCV h=10) | 0.0 | 3.4 | 96.6 | -0.080 |
| jpeg_light | Trung vị 3×3 | 0.0 | 0.0 | 100.0 | -0.082 |
| jpeg_light | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.061 |
| jpeg_light | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.062 |
| jpeg_light | classical v2 | 0.0 | 0.0 | 100.0 | -0.092 |
| jpeg_light | scan v2 | 0.0 | 0.0 | 100.0 | -0.090 |
| jpeg_light | auto v2 | 0.0 | 0.0 | 100.0 | -0.059 |
| jpeg_heavy | classical v1 | 0.0 | 23.0 | 77.0 | -0.027 |
| jpeg_heavy | scan v1 | 0.0 | 10.3 | 89.7 | -0.023 |
| jpeg_heavy | auto v1 | 0.0 | 5.7 | 94.3 | -0.035 |
| jpeg_heavy | NLM (OpenCV h=10) | 11.5 | 9.2 | 79.3 | -0.052 |
| jpeg_heavy | Trung vị 3×3 | 1.1 | 72.4 | 26.4 | -0.006 |
| jpeg_heavy | Unsharp (a=0,6) | 0.0 | 0.0 | 100.0 | -0.026 |
| jpeg_heavy | Pipeline đơn giản (NLM + unsharp) | 11.5 | 11.5 | 77.0 | -0.038 |
| jpeg_heavy | classical v2 | 0.0 | 0.0 | 100.0 | -0.047 |
| jpeg_heavy | scan v2 | 0.0 | 10.3 | 89.7 | -0.023 |
| jpeg_heavy | auto v2 | 0.0 | 25.3 | 74.7 | -0.030 |
| gaussian_blur_light | classical v1 | 21.8 | 36.8 | 41.4 | -0.005 |
| gaussian_blur_light | scan v1 | 62.1 | 20.7 | 17.2 | +0.015 |
| gaussian_blur_light | auto v1 | 58.6 | 18.4 | 23.0 | +0.015 |
| gaussian_blur_light | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.162 |
| gaussian_blur_light | Trung vị 3×3 | 0.0 | 0.0 | 100.0 | -0.033 |
| gaussian_blur_light | Unsharp (a=0,6) | 98.9 | 1.1 | 0.0 | +0.030 |
| gaussian_blur_light | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.149 |
| gaussian_blur_light | classical v2 | 52.9 | 17.2 | 29.9 | +0.012 |
| gaussian_blur_light | scan v2 | 62.1 | 20.7 | 17.2 | +0.015 |
| gaussian_blur_light | auto v2 | 49.4 | 33.3 | 17.2 | +0.010 |
| gaussian_blur_heavy | classical v1 | 1.1 | 31.0 | 67.8 | -0.015 |
| gaussian_blur_heavy | scan v1 | 11.5 | 21.8 | 66.7 | -0.016 |
| gaussian_blur_heavy | auto v1 | 94.3 | 2.3 | 3.4 | +0.067 |
| gaussian_blur_heavy | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.077 |
| gaussian_blur_heavy | Trung vị 3×3 | 0.0 | 100.0 | 0.0 | -0.004 |
| gaussian_blur_heavy | Unsharp (a=0,6) | 64.4 | 35.6 | 0.0 | +0.012 |
| gaussian_blur_heavy | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.079 |
| gaussian_blur_heavy | classical v2 | 11.5 | 46.0 | 42.5 | -0.006 |
| gaussian_blur_heavy | scan v2 | 11.5 | 21.8 | 66.7 | -0.016 |
| gaussian_blur_heavy | auto v2 | 78.2 | 10.3 | 11.5 | +0.042 |
| motion_blur_light | classical v1 | 8.0 | 37.9 | 54.0 | -0.012 |
| motion_blur_light | scan v1 | 35.6 | 32.2 | 32.2 | +0.002 |
| motion_blur_light | auto v1 | 63.2 | 17.2 | 19.5 | +0.041 |
| motion_blur_light | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.142 |
| motion_blur_light | Trung vị 3×3 | 0.0 | 4.6 | 95.4 | -0.026 |
| motion_blur_light | Unsharp (a=0,6) | 69.0 | 31.0 | 0.0 | +0.017 |
| motion_blur_light | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.131 |
| motion_blur_light | classical v2 | 25.3 | 29.9 | 44.8 | -0.008 |
| motion_blur_light | scan v2 | 35.6 | 32.2 | 32.2 | +0.002 |
| motion_blur_light | auto v2 | 72.4 | 13.8 | 13.8 | +0.052 |
| motion_blur_heavy | classical v1 | 1.1 | 23.0 | 75.9 | -0.025 |
| motion_blur_heavy | scan v1 | 16.1 | 27.6 | 56.3 | -0.013 |
| motion_blur_heavy | auto v1 | 98.9 | 0.0 | 1.1 | +0.176 |
| motion_blur_heavy | NLM (OpenCV h=10) | 5.7 | 18.4 | 75.9 | -0.031 |
| motion_blur_heavy | Trung vị 3×3 | 0.0 | 74.7 | 25.3 | -0.007 |
| motion_blur_heavy | Unsharp (a=0,6) | 19.5 | 80.5 | 0.0 | +0.003 |
| motion_blur_heavy | Pipeline đơn giản (NLM + unsharp) | 5.7 | 13.8 | 80.5 | -0.034 |
| motion_blur_heavy | classical v2 | 6.9 | 23.0 | 70.1 | -0.017 |
| motion_blur_heavy | scan v2 | 16.1 | 27.6 | 56.3 | -0.013 |
| motion_blur_heavy | auto v2 | 98.9 | 0.0 | 1.1 | +0.176 |
| defocus_blur_light | classical v1 | 33.3 | 36.8 | 29.9 | +0.004 |
| defocus_blur_light | scan v1 | 67.8 | 18.4 | 13.8 | +0.019 |
| defocus_blur_light | auto v1 | 69.0 | 17.2 | 13.8 | +0.022 |
| defocus_blur_light | NLM (OpenCV h=10) | 0.0 | 0.0 | 100.0 | -0.134 |
| defocus_blur_light | Trung vị 3×3 | 0.0 | 10.3 | 89.7 | -0.017 |
| defocus_blur_light | Unsharp (a=0,6) | 92.0 | 8.0 | 0.0 | +0.021 |
| defocus_blur_light | Pipeline đơn giản (NLM + unsharp) | 0.0 | 0.0 | 100.0 | -0.123 |
| defocus_blur_light | classical v2 | 55.2 | 17.2 | 27.6 | +0.012 |
| defocus_blur_light | scan v2 | 67.8 | 18.4 | 13.8 | +0.019 |
| defocus_blur_light | auto v2 | 62.1 | 21.8 | 16.1 | +0.015 |
| defocus_blur_heavy | classical v1 | 0.0 | 20.7 | 79.3 | -0.018 |
| defocus_blur_heavy | scan v1 | 8.0 | 20.7 | 71.3 | -0.019 |
| defocus_blur_heavy | auto v1 | 88.5 | 6.9 | 4.6 | +0.180 |
| defocus_blur_heavy | NLM (OpenCV h=10) | 4.6 | 23.0 | 72.4 | -0.023 |
| defocus_blur_heavy | Trung vị 3×3 | 0.0 | 100.0 | 0.0 | -0.001 |
| defocus_blur_heavy | Unsharp (a=0,6) | 0.0 | 97.7 | 2.3 | +0.000 |
| defocus_blur_heavy | Pipeline đơn giản (NLM + unsharp) | 3.4 | 19.5 | 77.0 | -0.026 |
| defocus_blur_heavy | classical v2 | 0.0 | 20.7 | 79.3 | -0.020 |
| defocus_blur_heavy | scan v2 | 8.0 | 20.7 | 71.3 | -0.019 |
| defocus_blur_heavy | auto v2 | 62.1 | 4.6 | 33.3 | +0.151 |
