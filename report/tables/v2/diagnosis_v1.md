# Ma trận quyết định của bộ chẩn đoán Auto (v1) trên data/test

Ngưỡng dùng (dò trên tune OSR): {'noise_sigma': 6.7, 'impulse_percent': 1.1, 'edge_sharpness': 0.042, 'motion_spot': 3.6}. Hàng = tập (loại suy giảm thật), cột = quyết định.

## decided_denoise

| Tập | Số ảnh | none | bilateral | median |
|---|---|---|---|---|
| clean | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_noise | 87 | 17.2 % | 82.8 % | 0.0 % |
| salt_pepper | 87 | 23.0 % | 0.0 % | 77.0 % |
| jpeg | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_blur | 87 | 100.0 % | 0.0 % | 0.0 % |
| motion_blur | 87 | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur | 87 | 100.0 % | 0.0 % | 0.0 % |
| shadow_synthetic | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_noise_light | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_noise_heavy | 87 | 0.0 % | 100.0 % | 0.0 % |
| salt_pepper_light | 87 | 100.0 % | 0.0 % | 0.0 % |
| salt_pepper_heavy | 87 | 17.2 % | 0.0 % | 82.8 % |
| jpeg_light | 87 | 100.0 % | 0.0 % | 0.0 % |
| jpeg_heavy | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_blur_light | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_blur_heavy | 87 | 100.0 % | 0.0 % | 0.0 % |
| motion_blur_light | 87 | 100.0 % | 0.0 % | 0.0 % |
| motion_blur_heavy | 87 | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur_light | 87 | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur_heavy | 87 | 100.0 % | 0.0 % | 0.0 % |
| shadow_jung | 87 | 100.0 % | 0.0 % | 0.0 % |
| shadow_rdd | 545 | 100.0 % | 0.0 % | 0.0 % |
| combined | 87 | 72.4 % | 27.6 % | 0.0 % |

## decided_blur

| Tập | Số ảnh | none | motion | defocus | gaussian |
|---|---|---|---|---|---|
| clean | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| gaussian_noise | 87 | 100.0 % | 0.0 % | 0.0 % | 0.0 % |
| salt_pepper | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| jpeg | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| gaussian_blur | 87 | 24.1 % | 0.0 % | 1.1 % | 74.7 % |
| motion_blur | 87 | 1.1 % | 98.9 % | 0.0 % | 0.0 % |
| defocus_blur | 87 | 33.3 % | 0.0 % | 64.4 % | 2.3 % |
| shadow_synthetic | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| gaussian_noise_light | 87 | 100.0 % | 0.0 % | 0.0 % | 0.0 % |
| gaussian_noise_heavy | 87 | 100.0 % | 0.0 % | 0.0 % | 0.0 % |
| salt_pepper_light | 87 | 100.0 % | 0.0 % | 0.0 % | 0.0 % |
| salt_pepper_heavy | 87 | 97.7 % | 2.3 % | 0.0 % | 0.0 % |
| jpeg_light | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| jpeg_heavy | 87 | 75.9 % | 24.1 % | 0.0 % | 0.0 % |
| gaussian_blur_light | 87 | 87.4 % | 0.0 % | 12.6 % | 0.0 % |
| gaussian_blur_heavy | 87 | 0.0 % | 0.0 % | 82.8 % | 17.2 % |
| motion_blur_light | 87 | 37.9 % | 62.1 % | 0.0 % | 0.0 % |
| motion_blur_heavy | 87 | 0.0 % | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur_light | 87 | 88.5 % | 0.0 % | 1.1 % | 10.3 % |
| defocus_blur_heavy | 87 | 16.1 % | 0.0 % | 83.9 % | 0.0 % |
| shadow_jung | 87 | 100.0 % | 0.0 % | 0.0 % | 0.0 % |
| shadow_rdd | 545 | 98.0 % | 2.0 % | 0.0 % | 0.0 % |
| combined | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |

- Quyết định khử nhiễu đúng (đúng bộ lọc hoặc đúng là không lọc): 88.3 % trên 2459 ảnh.
- Phát hiện có/không mờ đúng: 84.7 %; nhận đúng loại mờ trên ảnh mờ: 50.3 % (870 ảnh).
