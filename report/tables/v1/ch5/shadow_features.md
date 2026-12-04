# Độ đều chiếu sáng của nền giấy trước/sau khử bóng

shadow_score = (P90 − P10)/P90 của nền ước lượng (giãn nở + trung vị); background_cv = std/mean của nền. Giá trị nhỏ ⇒ chiếu sáng đều. Homomorphic dùng tham số dò trên OSR (cutoff 0,005, P99, như configs/shadow_benchmark.yaml).

| dataset | method | count | shadow_score | background_cv |
|---|---|---|---|---|
| shadow_jung | input | 87 | 0.320 | 0.154 |
| shadow_jung | divide | 87 | 0.008 | 0.009 |
| shadow_jung | homomorphic | 87 | 0.117 | 0.065 |
| shadow_jung | frequency | 87 | 0.073 | 0.047 |
| shadow_jung | whiten_paper (scan/auto) | 87 | 0.030 | 0.043 |
| shadow_jung | GT | 87 | 0.168 | 0.086 |
| shadow_rdd | input | 545 | 0.549 | 0.307 |
| shadow_rdd | divide | 545 | 0.023 | 0.017 |
| shadow_rdd | homomorphic | 545 | 0.248 | 0.132 |
| shadow_rdd | frequency | 545 | 0.061 | 0.046 |
| shadow_rdd | whiten_paper (scan/auto) | 545 | 0.260 | 0.166 |
| shadow_rdd | GT | 545 | 0.174 | 0.090 |
