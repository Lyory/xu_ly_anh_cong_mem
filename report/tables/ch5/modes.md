# So sánh ba chế độ (v2) trên các tập test có GT (PSNR* dB / SSIM)

Tắt phối cảnh và chỉnh nghiêng để giữ tọa độ pixel. PSNR* = PSNR sau bù sáng toàn cục. Lấy từ report/tables/v2/runs_v2.csv (cùng cấu hình với lệnh modes); số v1 ở report/tables/v1/ch5/modes.md.

| Tập | Số ảnh | input | classical | scan | auto |
|---|---|---|---|---|---|
| gaussian_noise | 87 | 24.80 / 0.501 | 24.13 / 0.754 | 19.33 / 0.381 | 23.64 / 0.840 |
| salt_pepper | 87 | 21.34 / 0.652 | 18.61 / 0.575 | 19.17 / 0.617 | 21.44 / 0.769 |
| jpeg | 87 | 31.15 / 0.930 | 21.87 / 0.836 | 22.03 / 0.868 | 22.09 / 0.855 |
| gaussian_blur | 87 | 26.11 / 0.814 | 21.91 / 0.822 | 22.46 / 0.838 | 22.41 / 0.837 |
| motion_blur | 87 | 24.93 / 0.759 | 21.09 / 0.742 | 21.42 / 0.757 | 23.55 / 0.891 |
| defocus_blur | 87 | 25.12 / 0.765 | 21.29 / 0.761 | 21.71 / 0.779 | 23.22 / 0.881 |
| shadow_synthetic | 87 | 17.31 / 0.889 | 23.22 / 0.909 | 22.00 / 0.903 | 22.59 / 0.903 |
| combined | 87 | 15.31 / 0.353 | 19.92 / 0.535 | 17.67 / 0.263 | 19.69 / 0.651 |
| shadow_jung | 87 | 19.93 / 0.879 | 20.61 / 0.808 | 19.81 / 0.824 | 20.51 / 0.838 |
| shadow_rdd | 545 | 16.65 / 0.832 | 23.05 / 0.767 | 17.78 / 0.727 | 17.95 / 0.731 |
