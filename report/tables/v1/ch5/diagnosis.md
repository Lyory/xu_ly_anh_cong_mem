# Ma trận quyết định của bộ chẩn đoán Auto trên data/test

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
| shadow_jung | 87 | 100.0 % | 0.0 % | 0.0 % | 0.0 % |
| shadow_rdd | 545 | 98.0 % | 2.0 % | 0.0 % | 0.0 % |
| combined | 87 | 98.9 % | 1.1 % | 0.0 % | 0.0 % |

- Quyết định khử nhiễu đúng (đúng bộ lọc hoặc đúng là không lọc): 93.1 % trên 1415 ảnh.
- Phát hiện có/không mờ đúng: 89.3 %; nhận đúng loại mờ trên ảnh mờ: 59.8 % (348 ảnh).
