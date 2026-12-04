# Ma trận quyết định của bộ chẩn đoán Auto (hiện tại) trên data/test

Ngưỡng dùng (dò trên tune OSR): {'noise_sigma': 3.3, 'impulse_percent': 0.6, 'edge_sharpness': 0.058, 'motion_spot': 3.0, 'edge_sharpness_noisy': 0.056, 'motion_spot_noisy': 2.9, 'ring_depth': 3.35}. Hàng = tập (loại suy giảm thật), cột = quyết định.

## decided_denoise

| Tập | Số ảnh | none | bilateral | median |
|---|---|---|---|---|
| clean | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_noise | 87 | 0.0 % | 100.0 % | 0.0 % |
| salt_pepper | 87 | 17.2 % | 0.0 % | 82.8 % |
| jpeg | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_blur | 87 | 100.0 % | 0.0 % | 0.0 % |
| motion_blur | 87 | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur | 87 | 100.0 % | 0.0 % | 0.0 % |
| shadow_synthetic | 87 | 100.0 % | 0.0 % | 0.0 % |
| gaussian_noise_light | 87 | 17.2 % | 82.8 % | 0.0 % |
| gaussian_noise_heavy | 87 | 0.0 % | 100.0 % | 0.0 % |
| salt_pepper_light | 87 | 69.0 % | 0.0 % | 31.0 % |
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
| combined | 87 | 17.2 % | 82.8 % | 0.0 % |

## decided_blur

| Tập | Số ảnh | none | motion | defocus | gaussian |
|---|---|---|---|---|---|
| clean | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| gaussian_noise | 87 | 96.6 % | 3.4 % | 0.0 % | 0.0 % |
| salt_pepper | 87 | 92.0 % | 8.0 % | 0.0 % | 0.0 % |
| jpeg | 87 | 93.1 % | 6.9 % | 0.0 % | 0.0 % |
| gaussian_blur | 87 | 6.9 % | 0.0 % | 0.0 % | 93.1 % |
| motion_blur | 87 | 0.0 % | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur | 87 | 2.3 % | 0.0 % | 79.3 % | 18.4 % |
| shadow_synthetic | 87 | 96.6 % | 3.4 % | 0.0 % | 0.0 % |
| gaussian_noise_light | 87 | 97.7 % | 2.3 % | 0.0 % | 0.0 % |
| gaussian_noise_heavy | 87 | 92.0 % | 8.0 % | 0.0 % | 0.0 % |
| salt_pepper_light | 87 | 95.4 % | 4.6 % | 0.0 % | 0.0 % |
| salt_pepper_heavy | 87 | 86.2 % | 13.8 % | 0.0 % | 0.0 % |
| jpeg_light | 87 | 97.7 % | 2.3 % | 0.0 % | 0.0 % |
| jpeg_heavy | 87 | 55.2 % | 44.8 % | 0.0 % | 0.0 % |
| gaussian_blur_light | 87 | 29.9 % | 0.0 % | 0.0 % | 70.1 % |
| gaussian_blur_heavy | 87 | 0.0 % | 0.0 % | 9.2 % | 90.8 % |
| motion_blur_light | 87 | 17.2 % | 82.8 % | 0.0 % | 0.0 % |
| motion_blur_heavy | 87 | 0.0 % | 100.0 % | 0.0 % | 0.0 % |
| defocus_blur_light | 87 | 24.1 % | 0.0 % | 0.0 % | 75.9 % |
| defocus_blur_heavy | 87 | 0.0 % | 0.0 % | 63.2 % | 36.8 % |
| shadow_jung | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |
| shadow_rdd | 545 | 96.3 % | 3.7 % | 0.0 % | 0.0 % |
| combined | 87 | 24.1 % | 24.1 % | 0.0 % | 51.7 % |

- Quyết định khử nhiễu đúng (đúng bộ lọc hoặc đúng là không lọc): 95.1 % trên 2459 ảnh.
- Phát hiện có/không mờ đúng: 91.9 %; nhận đúng loại mờ trên ảnh mờ: 71.6 % (870 ảnh).
