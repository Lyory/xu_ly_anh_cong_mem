# Thời gian xử lý trên 130 ảnh chụp thật DocUNet (giây/ảnh, CPU, 1 tiến trình)

Ảnh vào cạnh dài ~1500–2000 px; classical giới hạn 1800 px, scan/auto 2600 px (như scan.py). t_perspective của scan/auto gồm tách giấy GrabCut + lưới mép + UVDoc (CPU). Lần gọi đầu nạp UVDoc. t_khác = tiền xử lý + diagnose() (chạy ở mọi chế độ, gồm textline_curves) + auto_plan (chỉ auto). paper_found_%: tỉ lệ ảnh nắn theo đường bao giấy (classical chỉ dùng khi không thấy tứ giác Canny).

| mode | count | total_seconds | median_seconds | t_perspective | t_deskew | t_dewarp | t_denoise | t_deblur | t_shadow | t_scan_style | t_khác | paper_found_% | uvdoc_accepted_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| classical | 130 | 2.36 | 2.38 | 0.256 | 0.256 | 0.219 | 0.602 | 0.128 | 0.130 | 0.000 | 0.772 | 49.231 | 0.000 |
| scan | 130 | 2.03 | 1.95 | 0.859 | 0.000 | 0.000 | 0.000 | 0.178 | 0.089 | 0.005 | 0.902 | 90.000 | 55.385 |
| auto | 130 | 2.09 | 2.03 | 0.853 | 0.027 | 0.000 | 0.000 | 0.179 | 0.085 | 0.005 | 0.942 | 90.000 | 55.385 |
