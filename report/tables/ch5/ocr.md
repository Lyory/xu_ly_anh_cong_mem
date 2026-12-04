# OCR Tesseract trên DocUNet: CER/WER trước và sau xử lý

Văn bản chuẩn = OCR Tesseract (eng, psm 3) của bản scan phẳng cùng tài liệu, theo giao thức DewarpNet/DocTr; vì vậy CER đo mức đọc được so với scan, không phải so với văn bản gõ tay. Chuẩn hóa: gộp khoảng trắng. CER có thể > 1 khi OCR sinh nhiều ký tự rác.

| subset | config | count | cer_mean | cer_median | wer_mean | wer_median |
|---|---|---|---|---|---|---|
| tất cả | input | 130 | 0.592 | 0.603 | 0.747 | 0.813 |
| tất cả | classical v1 | 130 | 0.499 | 0.514 | 0.670 | 0.712 |
| tất cả | scan v1 | 130 | 0.418 | 0.355 | 0.579 | 0.554 |
| tất cả | auto v1 | 130 | 0.422 | 0.366 | 0.590 | 0.559 |
| tất cả | classical | 130 | 0.474 | 0.431 | 0.653 | 0.664 |
| tất cả | scan | 130 | 0.353 | 0.191 | 0.486 | 0.376 |
| tất cả | auto | 130 | 0.355 | 0.193 | 0.497 | 0.363 |
| tất cả | uvdoc (chỉ UVDoc) | 130 | 0.402 | 0.253 | 0.528 | 0.371 |
| nhiều chữ (≥ 150 từ) | input | 108 | 0.573 | 0.619 | 0.715 | 0.811 |
| nhiều chữ (≥ 150 từ) | classical v1 | 108 | 0.484 | 0.526 | 0.650 | 0.712 |
| nhiều chữ (≥ 150 từ) | scan v1 | 108 | 0.380 | 0.320 | 0.531 | 0.495 |
| nhiều chữ (≥ 150 từ) | auto v1 | 108 | 0.379 | 0.333 | 0.528 | 0.506 |
| nhiều chữ (≥ 150 từ) | classical | 108 | 0.450 | 0.431 | 0.618 | 0.638 |
| nhiều chữ (≥ 150 từ) | scan | 108 | 0.312 | 0.166 | 0.442 | 0.315 |
| nhiều chữ (≥ 150 từ) | auto | 108 | 0.313 | 0.174 | 0.439 | 0.302 |
| nhiều chữ (≥ 150 từ) | uvdoc (chỉ UVDoc) | 108 | 0.348 | 0.250 | 0.457 | 0.353 |
