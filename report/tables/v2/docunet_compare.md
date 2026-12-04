# DocUNet trước/sau cải tiến hình học (MS-SSIM ↑ / LD ↓)

130 ảnh chung. Thiết kế v2 (UVDoc trên khung bao giấy, dự phòng UVDoc cả ảnh) được chọn chỉ trên tài liệu 1–32; nửa 33–65 là kiểm chứng. Chênh LD < 0,3 không có ý nghĩa (xem docunet.md).

| Cấu hình | 1–32 (chọn thiết kế) | 33–65 (giữ lại, không dùng khi chọn) | tất cả |
|---|---:|---:|---:|
| Ảnh gốc | 0.250 / 22.07 | 0.250 / 19.14 | 0.250 / 20.58 |
| scan_geometry v1 | 0.357 / 16.24 | 0.399 / 14.13 | 0.378 / 15.17 |
| scan_geometry v2 | 0.442 / 11.13 | 0.514 / 9.95 | 0.479 / 10.53 |
| scan_full v1 | 0.355 / 16.99 | 0.426 / 14.28 | 0.391 / 15.62 |
| scan_full v2 | 0.463 / 10.55 | 0.522 / 8.46 | 0.493 / 9.49 |
| auto v1 | 0.363 / 17.18 | 0.423 / 13.94 | 0.393 / 15.53 |
| auto v2 | 0.475 / 10.26 | 0.522 / 7.90 | 0.499 / 9.06 |
| UVDoc (chỉ UVDoc) | 0.533 / 6.29 | 0.577 / 8.04 | 0.556 / 7.18 |
