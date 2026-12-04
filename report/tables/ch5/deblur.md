# Khử mờ trên ba tập mờ (87 ảnh Jung mỗi tập)

edge_sharpness = |Laplacian|/|gradient| trên 1 % biên mạnh nhất (đặc trưng chẩn đoán mờ); càng gần hàng clean (GT) càng tốt. PSNR thô vì các phương pháp không đổi độ sáng giấy.

| dataset | method | psnr | ssim | edge_sharpness | seconds |
|---|---|---|---|---|---|
| motion_blur | input | 24.93 | 0.759 | 0.071 | 0.00 |
| motion_blur | unsharp a=0.6 (classical) | 25.05 | 0.770 | 0.084 | 0.47 |
| motion_blur | unsharp a=0.28 (scan) | 25.01 | 0.766 | 0.078 | 0.45 |
| motion_blur | Wiener PSF Gaussian σ=1.5 | 23.50 | 0.740 | 0.075 | 1.40 |
| motion_blur | Wiener PSF đĩa r=3 | 20.94 | 0.583 | 0.104 | 1.38 |
| motion_blur | Wiener PSF chuyển động (cepstrum) | 28.41 | 0.868 | 0.097 | 1.41 |
| motion_blur | Richardson–Lucy PSF chuyển động | 26.59 | 0.825 | 0.084 | 16.82 |
| motion_blur | Auto (chọn theo chẩn đoán) | 29.15 | 0.887 | 0.097 | 1.36 |
| motion_blur | clean (GT) | – | – | 0.131 | – |
| defocus_blur | input | 25.12 | 0.765 | 0.037 | 0.00 |
| defocus_blur | unsharp a=0.6 (classical) | 25.33 | 0.775 | 0.044 | 0.47 |
| defocus_blur | unsharp a=0.28 (scan) | 25.23 | 0.770 | 0.041 | 0.47 |
| defocus_blur | Wiener PSF Gaussian σ=1.5 | 25.27 | 0.804 | 0.039 | 1.38 |
| defocus_blur | Wiener PSF đĩa r=3 | 29.30 | 0.905 | 0.082 | 1.36 |
| defocus_blur | Wiener PSF chuyển động (cepstrum) | 25.56 | 0.792 | 0.074 | 1.38 |
| defocus_blur | Richardson–Lucy PSF chuyển động | 25.79 | 0.799 | 0.046 | 17.48 |
| defocus_blur | Auto (chọn theo chẩn đoán) | 28.47 | 0.882 | 0.074 | 0.74 |
| defocus_blur | clean (GT) | – | – | 0.131 | – |
| gaussian_blur | input | 26.11 | 0.814 | 0.038 | 0.00 |
| gaussian_blur | unsharp a=0.6 (classical) | 26.67 | 0.837 | 0.042 | 0.41 |
| gaussian_blur | unsharp a=0.28 (scan) | 26.39 | 0.826 | 0.040 | 0.38 |
| gaussian_blur | Wiener PSF Gaussian σ=1.5 | 27.26 | 0.888 | 0.050 | 1.11 |
| gaussian_blur | Wiener PSF đĩa r=3 | 25.72 | 0.801 | 0.052 | 1.09 |
| gaussian_blur | Wiener PSF chuyển động (cepstrum) | 26.40 | 0.831 | 0.046 | 1.00 |
| gaussian_blur | Richardson–Lucy PSF chuyển động | 26.75 | 0.840 | 0.043 | 12.53 |
| gaussian_blur | Auto (chọn theo chẩn đoán) | 26.29 | 0.825 | 0.040 | 0.14 |
| gaussian_blur | clean (GT) | – | – | 0.131 | – |
