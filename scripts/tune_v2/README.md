# Script dò tham số cho vòng cải tiến v2 (chỉ dùng tập tune)

Script khảo sát đã dùng khi chọn cải tiến v2. Mọi script chạy trên `data/tune/osr_synth` (GT OSR + suy giảm sinh bằng
`python -m scripts.make_test_sets --root data/tune/osr_synth --seed 1`) hoặc nửa DocUNet tài liệu 1–32, **không chạy
trên data/test**. Chạy từ thư mục gốc repo: `python scripts/tune_v2/<tên>.py <file_csv_ra>`.

| Script | Câu hỏi | Kết quả lưu ở |
|---|---|---|
| `feat2.py` | Độ sắc biên sau NLM và cepstrum có trừ phổ nhiễu có tách được mờ dưới nhiễu không? | (in ra màn hình) |
| `den.py` | Bilateral d, σc = k·σ̂ so với NLM h = k·σ̂ ở σ = 5/10/15/30 | `report/tables/v2/tune/denoise_grid.csv` |
| `e2e.py` | Biến thể Auto end-to-end: K Wiener khi có nhiễu, có/không làm nét nhẹ, Classical có/không làm nét. Lần 1 dùng các biến thể trong `_OLD`, lần 2 dùng `VARIANTS` | `report/tables/v2/tune/e2e_variants_{1,2}.csv` |
| `ring.py` | Độ sâu vòng cepstrum phân biệt mất nét với Gaussian nhẹ | (in ra màn hình) |
| `gate.py` | Ngưỡng độ sắc biên để giải chập Gaussian (ảnh không nhiễu) | `report/tables/v2/tune/gaussian_deconv_gate.csv` |
| `geom.py` | Cách gọi UVDoc trong chế độ scan/auto (DocUNet tài liệu 1–32) | `report/tables/v2/tune/geometry_docunet_1_32_*.csv` (chấm bằng `scripts/eval_docunet.py`) |

Ngưỡng chẩn đoán dò bằng `python -m scripts.tune_auto --test data/test` → `report/tables/auto_thresholds.csv`.
