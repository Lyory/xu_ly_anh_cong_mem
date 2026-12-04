# Thời gian xử lý trên 130 ảnh chụp thật DocUNet (giây/ảnh, CPU, 1 tiến trình)

Ảnh vào cạnh dài ~1500–2000 px; classical giới hạn 1800 px, scan/auto 2600 px (như scan.py). t_perspective của scan/auto gồm tách giấy GrabCut + lưới mép + UVDoc (CPU). Lần gọi đầu nạp UVDoc. t_khác = tiền xử lý + diagnose() (chạy ở mọi chế độ, gồm textline_curves) + auto_plan (chỉ auto). paper_found_%: tỉ lệ ảnh nắn theo đường bao giấy (classical chỉ dùng khi không thấy tứ giác Canny).

| mode | count | total_seconds | median_seconds | t_perspective | t_deskew | t_dewarp | t_denoise | t_deblur | t_shadow | t_scan_style | t_khác | paper_found_% | uvdoc_accepted_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| classical | 130 | 3.92 | 3.95 | 0.322 | 0.321 | 0.286 | 2.665 | 0.169 | 0.156 | 0.000 | 0.004 | 49.231 | 0.000 |
| scan | 130 | 1.42 | 1.35 | 1.031 | 0.000 | 0.000 | 0.000 | 0.253 | 0.124 | 0.004 | 0.003 | 95.385 | 75.385 |
| auto | 130 | 1.22 | 1.20 | 1.008 | 0.013 | 0.000 | 0.000 | 0.016 | 0.118 | 0.005 | 0.063 | 95.385 | 74.615 |
