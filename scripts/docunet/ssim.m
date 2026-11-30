function ssimval = ssim(A, ref)
% SSIM theo mặc định của MATLAB (Image Processing Toolbox, R2014a+), vì Octave
% image 2.14 không có ssim: cửa sổ Gaussian sigma 1.5 cỡ 11x11, đệm 'replicate',
% C1 = (0.01 L)^2, C2 = (0.03 L)^2, C3 = C2/2, L là dải giá trị của kiểu dữ liệu.
  if isinteger(A)
    L = double(intmax(class(A))) - double(intmin(class(A)));
  else
    L = 1;
  end
  A = double(A);
  ref = double(ref);
  C1 = (0.01 * L)^2;
  C2 = (0.03 * L)^2;
  g = fspecial('gaussian', 11, 1.5);
  f = @(x) imfilter(x, g, 'conv', 'replicate');
  mux = f(A);
  muy = f(ref);
  muxy = mux .* muy;
  mux2 = mux .^ 2;
  muy2 = muy .^ 2;
  sigmax2 = f(A .^ 2) - mux2;
  sigmay2 = f(ref .^ 2) - muy2;
  sigmaxy = f(A .* ref) - muxy;
  map = ((2 * muxy + C1) .* (2 * sigmaxy + C2)) ./ ((mux2 + muy2 + C1) .* (sigmax2 + sigmay2 + C2));
  ssimval = mean(map(:));
end
