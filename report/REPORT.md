# Khôi phục ảnh tài liệu bị cong, bóng đổ và mờ

## 1. Mục tiêu và phạm vi

Xây dựng hệ thống khôi phục khả năng đọc và OCR từ ảnh chụp tài liệu. So sánh
phương pháp xử lý ảnh cổ điển với mô hình pretrained (UVDoc) và các phương pháp đã công bố. Đầu ra
gồm ảnh phục hồi, các bước trung gian, văn bản OCR và PDF tìm kiếm được.

Hệ thống không có thành phần cần huấn luyện. Phần U-Net/DewarpNet tự train trong các phiên bản trước
đã được gỡ bỏ. Chất lượng được đánh giá trên các bộ dữ liệu công khai có GT (Jung, OSR, RDD, DocUNet).

## 2. Cơ sở lý thuyết

Mô hình ảnh quan sát xấp xỉ: `I = JPEG(Blur(Warp(R × L)) + n)`, trong đó R là ảnh
phản xạ tài liệu sạch, L là trường chiếu sáng, Warp là biến dạng hình học, n là nhiễu.
Phân rã này chỉ gần đúng: mờ không gian biến thiên và vùng tự che khuất không thể
khôi phục đầy đủ bằng mô hình 2D đơn giản.

### 2.1 Biên và hình học

Sobel/Prewitt xấp xỉ đạo hàm bậc nhất theo hai trục; Scharr giảm bất đẳng hướng.
Magnitude `sqrt(Gx² + Gy²)` biểu thị độ mạnh của chuyển tiếp cường độ. Laplacian
là đạo hàm bậc hai, nhạy với nhiễu; LoG làm trơn Gaussian trước Laplacian. Canny
kết hợp làm trơn, non-maximum suppression và hysteresis để tạo biên mảnh liên kết.
Không mặc định Canny luôn tốt nhất: chọn bằng tỉ lệ tìm được trang và sai số góc
trên cùng tập bóng, sau khi hiệu chỉnh tham số chỉ trên validation.

Contour bốn điểm xác định homography nắn phối cảnh phẳng. HoughLinesP ước lượng
góc nghiêng từ trung vị các đoạn gần ngang; projection profile tối đa hóa phương
sai tổng hàng; minAreaRect dùng hình chữ nhật bao vùng chữ. Deskew là xoay toàn
cục; dewarp xử lý độ cong cục bộ bằng trường tọa độ.

### 2.2 Bóng, nhiễu và mờ

Ước lượng nền bằng dilation và median rồi chia ảnh cho nền giảm biến thiên ánh
sáng chậm. Homomorphic chuyển nhân chiếu sáng thành cộng trong log, loại thành
phần tần số thấp. Hai cách có thể xóa nét nhạt hoặc làm sai màu nếu nền chứa hình.
Cách thứ ba, `frequency`, dựa trên FSENet (Li và cs., ICCV 2023). Ảnh được tách bằng tháp
Laplacian, nền chỉ ước lượng trên dải tần thấp, rồi mỗi dải được nhân với hệ số *màu giấy / nền*.
Màu giấy đích lấy từ vùng giấy được chiếu sáng, thay vì ép về 255.

Mean/Gaussian làm trơn và có thể mất chữ nhỏ. Median bền với xung muối tiêu;
bilateral dùng trọng số không gian và cường độ để giữ biên; NLM tìm patch giống
nhau; Wiener không gian điều chỉnh theo phương sai cục bộ và công suất nhiễu.
Đây là kỳ vọng lý thuyết cần kiểm chứng bằng bảng thực nghiệm, không phải kết
luận rằng NLM/bilateral luôn thắng trên mọi ảnh Gaussian.

FFT biểu diễn năng lượng theo tần số. Gaussian blur làm giảm tần số cao; motion
blur có thể tạo dải triệt tiêu gần vuông góc hướng chuyển động trong phổ. Nội dung
dòng chữ cũng tạo hướng phổ nên ước lượng PSF dễ nhầm. Wiener tần số dùng
`H* / (|H|² + K)`; Richardson–Lucy lặp nhân theo mô hình PSF, nhạy với PSF sai và
nhiễu. Khử nhiễu trước deconvolution giúp hạn chế khuếch đại nhiễu; unsharp là
baseline tăng nét, không phục hồi thông tin đã mất.

### 2.3 Mô hình pretrained UVDoc

UVDoc (pretrained, không train lại) dự đoán lưới lấy mẫu ngược để nắn trang cong. Mô hình chỉ được dùng
trong chế độ quét và chỉ được nhận khi kiểm tra cổ điển xác nhận có lợi: các đường kẻ còn thẳng, hoặc độ
cong dòng chữ giảm và lượng mực được giữ lại.

## 3. Thiết kế thực nghiệm

1. Thu thập tài liệu sạch được phép sử dụng, loại trùng; tách train/val/test theo
   tài liệu nguồn trước khi sinh bóng/mờ/nhiễu/cong. Giữ seed và manifest.
2. Chụp 100–150 ảnh thực: trang phẳng, cuộn sách, bóng mềm/cứng, motion blur,
   nhiều mức nhiễu; chép text chuẩn UTF-8 và ghi thiết bị, ánh sáng, loại suy giảm.
3. Chọn siêu tham số và ngưỡng chẩn đoán trên validation; chỉ đánh giá test cuối.
4. So sánh input, classical, chế độ scan, UVDoc và các phương pháp đã công bố.
5. Ablation bỏ dewarp/shadow/denoise/deblur với classical; thử đổi thứ tự denoise/deblur, shadow/dewarp.
6. Thí nghiệm bộ lọc dùng cùng ảnh nhiễu cho mọi phương pháp. Báo mean/std và
   thời gian trên cùng máy; contour báo detection rate và corner error, tránh
   chỉ báo lỗi trên những ảnh tìm được biên mà bỏ qua các ca thất bại.

Các lệnh chạy và cấu hình nằm trong README. Hai dataset riêng chưa phải dữ liệu
phối hợp đủ mọi suy giảm; cần bổ sung test tổ hợp trên cùng canvas trước khi
tuyên bố mô hình tổng quát hóa cho ảnh vừa cong vừa bóng vừa mờ.

## 4. Chỉ số và diễn giải

PSNR/SSIM/MS-SSIM cần GT sạch đã căn chỉnh. Không so ảnh crop/resize lệch với scan
và coi điểm là chất lượng phục hồi. CER/WER cần transcription thật, giữ quy tắc
Unicode/hoa thường/khoảng trắng thống nhất; CER có thể vượt 1 nếu nhiều insertion.
Ảnh không GT chỉ báo OCR nếu có text chuẩn, sharpness và thời gian, kèm đánh giá
đọc thủ công. Sobel sharpness có thể tăng do nhiễu, không đủ kết luận chất lượng.

`ld_map_epe_px` là sai số endpoint bmap theo pixel, không phải Local Distortion
DocUNet chính thức. MS-SSIM hiện dùng Gaussian moments với biên reflect, cần giữ
cùng implementation khi so sánh. Báo cáo rõ package/version khi đối chiếu bài báo.

## 5. Kết quả

| Thí nghiệm | Bảng đầu ra | Tình trạng cần hoàn tất |
|---|---|---|
| Denoise trên cùng nhiễu | denoise_comparison.csv | Chạy trên test sạch đa dạng |
| Biên khi có bóng | edge_comparison.csv | Hiệu chỉnh validation, đánh giá test |
| Pipeline tổng hợp | evaluation.csv | Chạy trên test độc lập |
| Bỏ module/đổi thứ tự | ablation.csv | Chạy trên test độc lập |
| Ảnh thật, OCR | real.csv | Thu thập ảnh và text chuẩn |

Thử nghiệm trên 16 vùng chữ in của một ảnh chụp tiếng Anh cho CER 9,15% ở ảnh
gốc, 2,82% với Magic Color, 2,46% với đen trắng mềm và 3,17% với Sauvola.
Kết quả giới hạn ở 284 ký tự trong các vùng cắt tay. Xem
[cấu hình, kết quả và cách tái lập](tables/anh3_printed_ocr.md).

Trên benchmark công khai của Jung et al. (ACCV 2018, 87 ảnh có GT căn pixel), khử bóng
homomorphic đạt PSNR 19,96 dB. Ảnh gốc là 14,87 dB, Kligler (CVPR 2018) đạt 19,04 dB
và Water-Filling đạt 23,38 dB. Protocol đã được kiểm chứng bằng cách tái tạo đúng số
liệu baseline của bài báo. Xem [bảng đầy đủ](tables/jung_shadow.md).

Kiểm tra chéo tập dữ liệu, trình bày theo FSENet (RMSE/PSNR/SSIM): tham số `frequency` được dò trên
OSR rồi chạy một lần trên hai tập chưa từng thấy. Trên RDD (545 ảnh), PSNR tăng từ 16,17 dB (ảnh gốc)
lên 22,93 dB, còn `divide` cũ chỉ đạt 12,37 dB. Trên Jung, PSNR đạt 18,99 dB, vẫn kém homomorphic
(19,61 dB) và Water-Filling (23,38 dB). Xem [phân tích và hình so sánh](tables/shadow_cross_dataset.md).

## 6. Hạn chế và hướng phát triển

Không thể khôi phục chữ bị che khuất hoặc mất hoàn toàn do mờ. Baseline dewarp
chỉ mô hình hóa độ cong dọc trên trang nhiều dòng; contour dễ nhầm khi bóng đậm
hoặc nền gần màu giấy. Synthetic 2D có domain gap với trang cong 3D. Khử bóng
bằng chia nền làm bạc màu các vùng ảnh tối lớn, vì coi chúng là bóng.

Ưu tiên tiếp theo: đánh giá OCR tiếng Việt, thêm Kligler vào kiểm tra chéo, thêm dữ liệu
tổ hợp. Lưu seed, manifest và bảng thử nghiệm để kết quả có thể tái lập.

## Tài liệu tham khảo

- [UVDoc — code, weights và quy ước grid](https://github.com/tanguymagne/UVDoc).
- [PyTorch MS-SSIM — loss khả vi](https://github.com/VainF/pytorch-msssim).
