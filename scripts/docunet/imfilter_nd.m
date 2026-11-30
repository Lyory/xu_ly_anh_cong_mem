function out = imfilter_nd(im, h)
% imfilter của Octave từ chối ảnh nhiều kênh (đặc trưng SIFT 128 kênh) mà MATLAB
% vẫn nhận; lọc từng kênh cho cùng kết quả ('same', 'replicate', giữ kiểu dữ liệu).
out = zeros(size(im), class(im));
for c = 1:size(im, 3)
  out(:, :, c) = imfilter(im(:, :, c), h, 'same', 'replicate');
end
end
