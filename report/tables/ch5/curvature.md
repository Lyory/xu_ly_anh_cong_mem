# Độ cong dòng chữ trước/sau nắn trên DocUNet (130 ảnh)

curvature_px: độ lệch trung vị của dòng chữ so với đường thẳng (px, ảnh chuẩn hóa rộng 1000 px), đo bằng tương quan chéo profile giữa các dải dọc (src.classical.dewarp_classic.text_line_curvature).

| config | count | curvature_px | curvature_median_px | ink_fraction |
|---|---|---|---|---|
| scan phẳng (GT) | 130 | 0.64 | 0.37 | 0.124 |
| input | 130 | 3.43 | 3.28 | 0.129 |
| classical v1 | 130 | 2.88 | 2.50 | 0.133 |
| scan v1 | 130 | 1.94 | 1.71 | 0.138 |
| auto v1 | 130 | 1.90 | 1.64 | 0.139 |
| classical | 130 | 2.91 | 2.35 | 0.135 |
| scan | 130 | 1.56 | 1.24 | 0.139 |
| auto | 130 | 1.55 | 1.25 | 0.142 |
| uvdoc (chỉ UVDoc) | 130 | 1.21 | 1.15 | 0.121 |
