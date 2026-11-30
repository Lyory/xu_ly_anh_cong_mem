function out = imresize(in, sz, method)
% imresize kiểu MATLAB (bicubic, có khử răng cưa khi thu nhỏ), che bản của Octave
% vốn không khử răng cưa. Hỗ trợ đúng các cách gọi trong code đánh giá DocUNet:
% imresize(A, scale), imresize(A, [h w]), method 'bicubic' (mặc định) hoặc 'nearest'.
if nargin < 3
  method = 'bicubic';
end
in_size = [size(in, 1), size(in, 2)];
if isscalar(sz)
  scale = [sz sz];
  out_size = ceil(in_size * sz);
else
  out_size = sz(1:2);
  scale = out_size ./ in_size;
end
if strcmp(method, 'nearest')
  kernel = @(x) double(-0.5 <= x & x < 0.5);
  width = 1;
else
  kernel = @cubic;
  width = 4;
end
cls = class(in);
[~, order] = sort(scale);  % MATLAB resize chiều có hệ số nhỏ nhất trước
out = in;
for dim = order
  W = weights_matrix(in_size(dim), out_size(dim), scale(dim), kernel, width, ~strcmp(method, 'nearest'));
  out = resize_dim(out, W, dim, cls);
end
end


function out = resize_dim(in, W, dim, cls)
if dim == 2
  in = permute(in, [2 1 3:ndims(in)]);
end
sz = size(in);
out = W * reshape(double(in), sz(1), []);
sz(1) = size(W, 1);
out = reshape(out, sz);
if dim == 2
  out = permute(out, [2 1 3:ndims(out)]);
end
if ~strcmp(cls, 'double')
  out = cast(out, cls);  % cast làm tròn và bão hòa như imresizemex
end
end


function W = weights_matrix(in_len, out_len, scale, kernel, width, antialias)
if scale < 1 && antialias
  h = @(x) scale * kernel(scale * x);
  width = width / scale;
else
  h = kernel;
end
x = (1:out_len)';
u = x / scale + 0.5 * (1 - 1 / scale);
left = floor(u - width / 2);
P = ceil(width) + 2;
ind = left + (0:P-1);
w = h(u - ind);
w = w ./ sum(w, 2);
aux = [1:in_len, in_len:-1:1];
ind = aux(mod(ind - 1, numel(aux)) + 1);
rows = repmat(x, 1, P);
W = sparse(rows(:), ind(:), w(:), out_len, in_len);
end


function f = cubic(x)
a = abs(x);
a2 = a .^ 2;
a3 = a .^ 3;
f = (1.5 * a3 - 2.5 * a2 + 1) .* (a <= 1) + (-0.5 * a3 + 2.5 * a2 - 4 * a + 2) .* ((1 < a) & (a <= 2));
end
