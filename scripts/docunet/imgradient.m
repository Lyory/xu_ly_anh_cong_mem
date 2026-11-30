function g = imgradient(img)
% Độ lớn gradient Sobel kiểu MATLAB (imgradientxy dùng imfilter 'replicate').
% Bản Octave dùng conv2 'same' (đệm 0) tạo gradient giả rất lớn ở mép ảnh,
% làm sai mặt nạ g/max(g) > 0.5 trong evalAlignedUnwarp (chỉ số AD).
img = double(img);
hy = fspecial('sobel');
gx = imfilter(img, hy', 'replicate');
gy = imfilter(img, hy, 'replicate');
g = sqrt(gx .^ 2 + gy .^ 2);
end
