# So sánh trực quan theo kịch bản (chọn tự động theo ΔSSIM của Auto v2 so với ảnh vào)

Mỗi hình: 3 ca tốt nhất / trung vị / tệ nhất. Ghi chú: quyết định của bộ chẩn đoán Auto v1 → v2.

## Suy giảm kết hợp (bóng + mờ + nhiễu σ=10) (`combined`)

Hình: [v2_ca_combined.png](v2_ca_combined.png)

- **tốt nhất** `rect_66.png`: ΔSSIM Auto v2 = +0.542; SSIM ảnh vào 0.352, Auto v1 0.165, Auto v2 0.894. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: bilateral · mờ: gaussian → Wiener gaussian.
- **trung vị** `rect_33.png`: ΔSSIM Auto v2 = +0.350; SSIM ảnh vào 0.430, Auto v1 0.253, Auto v2 0.780. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: bilateral · mờ: gaussian → Wiener gaussian.
- **tệ nhất** `rect_9.png`: ΔSSIM Auto v2 = -0.152; SSIM ảnh vào 0.394, Auto v1 0.311, Auto v2 0.242. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: bilateral · mờ: motion → Wiener motion.

## Nhiễu Gaussian σ=30 (`gaussian_noise_heavy`)

Hình: [v2_ca_gaussian_noise_heavy.png](v2_ca_gaussian_noise_heavy.png)

- **tốt nhất** `rect_66.png`: ΔSSIM Auto v2 = +0.604; SSIM ảnh vào 0.166, Auto v1 0.130, Auto v2 0.770. Chẩn đoán v1: khử nhiễu: bilateral · mờ: không → unsharp; v2: khử nhiễu: bilateral · mờ: không → không làm nét.
- **trung vị** `rect_19.png`: ΔSSIM Auto v2 = +0.417; SSIM ảnh vào 0.338, Auto v1 0.273, Auto v2 0.755. Chẩn đoán v1: khử nhiễu: bilateral · mờ: không → unsharp; v2: khử nhiễu: bilateral · mờ: không → không làm nét.
- **tệ nhất** `rect_64.png`: ΔSSIM Auto v2 = -0.208; SSIM ảnh vào 0.361, Auto v1 0.277, Auto v2 0.152. Chẩn đoán v1: khử nhiễu: bilateral · mờ: không → unsharp; v2: khử nhiễu: bilateral · mờ: motion → Wiener motion.

## Mờ chuyển động 9 px (`motion_blur`)

Hình: [v2_ca_motion_blur.png](v2_ca_motion_blur.png)

- **tốt nhất** `rect_67.png`: ΔSSIM Auto v2 = +0.355; SSIM ảnh vào 0.548, Auto v1 0.903, Auto v2 0.903. Chẩn đoán v1: khử nhiễu: không · mờ: motion → Wiener motion; v2: khử nhiễu: không · mờ: motion → Wiener motion.
- **trung vị** `rect_54.png`: ΔSSIM Auto v2 = +0.128; SSIM ảnh vào 0.787, Auto v1 0.915, Auto v2 0.915. Chẩn đoán v1: khử nhiễu: không · mờ: motion → Wiener motion; v2: khử nhiễu: không · mờ: motion → Wiener motion.
- **tệ nhất** `rect_74.png`: ΔSSIM Auto v2 = -0.047; SSIM ảnh vào 0.865, Auto v1 0.817, Auto v2 0.817. Chẩn đoán v1: khử nhiễu: không · mờ: motion → Wiener motion; v2: khử nhiễu: không · mờ: motion → Wiener motion.

## Mờ mất nét r=5 (`defocus_blur_heavy`)

Hình: [v2_ca_defocus_blur_heavy.png](v2_ca_defocus_blur_heavy.png)

- **tốt nhất** `rect_68.png`: ΔSSIM Auto v2 = +0.421; SSIM ảnh vào 0.431, Auto v1 0.852, Auto v2 0.852. Chẩn đoán v1: khử nhiễu: không · mờ: defocus → Wiener disk; v2: khử nhiễu: không · mờ: defocus → Wiener disk.
- **trung vị** `rect_48.png`: ΔSSIM Auto v2 = +0.151; SSIM ảnh vào 0.703, Auto v1 0.683, Auto v2 0.854. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: không · mờ: defocus → Wiener disk.
- **tệ nhất** `rect_65.png`: ΔSSIM Auto v2 = -0.123; SSIM ảnh vào 0.547, Auto v1 0.611, Auto v2 0.424. Chẩn đoán v1: khử nhiễu: không · mờ: defocus → Wiener disk; v2: khử nhiễu: không · mờ: gaussian → Wiener gaussian.

## Nhiễu muối tiêu 2 % (`salt_pepper`)

Hình: [v2_ca_salt_pepper.png](v2_ca_salt_pepper.png)

- **tốt nhất** `rect_72.png`: ΔSSIM Auto v2 = +0.376; SSIM ảnh vào 0.556, Auto v1 0.930, Auto v2 0.932. Chẩn đoán v1: khử nhiễu: median · mờ: không → unsharp; v2: khử nhiễu: median · mờ: không → không làm nét.
- **trung vị** `rect_37.png`: ΔSSIM Auto v2 = +0.168; SSIM ảnh vào 0.689, Auto v1 0.848, Auto v2 0.857. Chẩn đoán v1: khử nhiễu: median · mờ: không → unsharp; v2: khử nhiễu: median · mờ: không → không làm nét.
- **tệ nhất** `rect_9.png`: ΔSSIM Auto v2 = -0.652; SSIM ảnh vào 0.706, Auto v1 0.836, Auto v2 0.054. Chẩn đoán v1: khử nhiễu: median · mờ: không → unsharp; v2: khử nhiễu: median · mờ: motion → Wiener motion.

## Bóng thật (Jung) (`shadow_jung`)

Hình: [v2_ca_shadow_jung.png](v2_ca_shadow_jung.png)

- **tốt nhất** `rect_6.jpg`: ΔSSIM Auto v2 = +0.192; SSIM ảnh vào 0.420, Auto v1 0.579, Auto v2 0.612. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: không · mờ: không → không làm nét.
- **trung vị** `rect_54.jpg`: ΔSSIM Auto v2 = -0.035; SSIM ảnh vào 0.922, Auto v1 0.859, Auto v2 0.887. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: không · mờ: không → không làm nét.
- **tệ nhất** `rect_71.jpg`: ΔSSIM Auto v2 = -0.800; SSIM ảnh vào 0.887, Auto v1 0.800, Auto v2 0.087. Chẩn đoán v1: khử nhiễu: không · mờ: không → unsharp; v2: khử nhiễu: không · mờ: motion → Wiener motion.

