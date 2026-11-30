| Phương pháp | OSR (tune, 237) RMSE↓ | PSNR↑ | SSIM↑ | Jung (test, 87) RMSE↓ | PSNR↑ | SSIM↑ | RDD (test, 545) RMSE↓ | PSNR↑ | SSIM↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 38.00 | 17.14 | 0.907 | 47.75 | 14.87 | 0.879 | 50.44 | 16.17 | 0.832 |
| Water-Filling (ACCV'18) | – | – | – | **17.64** | **23.38** | **0.901** | – | – | – |
| divide (default) | 60.62 | 12.64 | 0.882 | 33.65 | 17.94 | 0.870 | 67.31 | 12.37 | 0.791 |
| homomorphic (OSR-tuned) | 58.55 | 12.90 | 0.886 | 27.80 | 19.61 | 0.879 | 43.49 | 15.72 | 0.842 |
| divide (OSR-tuned) | 63.40 | 12.22 | 0.884 | 36.07 | 17.33 | 0.874 | 70.87 | 11.90 | 0.793 |
| frequency L=0 (ablation) | 25.63 | 20.41 | **0.934** | 31.43 | 18.79 | 0.891 | 21.86 | 22.82 | 0.894 |
| **frequency (ours, OSR-tuned)** | **25.53** | **20.44** | **0.934** | 30.70 | 18.99 | 0.893 | **21.26** | **22.93** | **0.895** |

Thời gian trung bình của cả DocRestorer.restore (giây/ảnh, CPU, chạy song song nhiều tiến trình; phần lớn là chi phí chung của pipeline, không riêng bước khử bóng):

| Phương pháp | OSR | Jung | RDD |
|---|---:|---:|---:|
| divide (default) | 1.864 | 2.306 | 0.866 |
| homomorphic (OSR-tuned) | 2.033 | 2.462 | 0.942 |
| divide (OSR-tuned) | 1.893 | 2.210 | 0.839 |
| frequency L=0 (ablation) | 1.972 | 2.349 | 0.917 |
| frequency (ours, OSR-tuned) | 1.800 | 2.106 | 0.815 |

- Tập **Kligler** chưa có trên máy, bỏ qua (xem `data/test/README.md`).
