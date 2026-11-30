function eval_docunet(gtdir, imdir, outcsv, ks)
% Chấm output trên DocUNet giống evalScript.m của UVDoc (MS-SSIM, LD, AD) và ghi
% CSV từng ảnh: k,m,ad,ms,ld. ks là danh sách chỉ số tài liệu để chia việc
% cho nhiều tiến trình. Cần SIFTflow (mex đã biên dịch) và các file .m của UVDoc trong path;
% gọi `pkg load image` TRƯỚC addpath scripts/docunet để imresize/ssim ở đây che bản của Octave.
fid = fopen(outcsv, 'w');
for k = ks
  gt = sprintf('%s/%d.png', gtdir, k);
  if ~isfile(gt)
    continue
  end
  % Giữ đúng evalScript.m: rimg bị gán đè trong vòng m nên ảnh m=2 resize GT thêm một lần.
  rimg = rgb2gray(imread(gt));
  for m = 1:2
    pred = sprintf('%s/%d_%d.png', imdir, k, m);
    if ~isfile(pred)
      fprintf('missing %s\n', pred);
      continue
    end
    ximg = imread(pred);
    if size(ximg, 3) == 3
      ximg = rgb2gray(ximg);
    end
    [rh, rw] = size(rimg);
    rimg = imresize(rimg, sqrt(598400 / (rh * rw)), 'bicubic');
    [rh, rw] = size(rimg);
    ximg = imresize(ximg, [rh rw], 'bicubic');
    [vx, vy] = siftFlow(rimg, ximg);
    ad = evalAlignedUnwarp(ximg, rimg, vx, vy);
    [ms, ld] = evalUnwarp(ximg, rimg, vx, vy);
    fprintf(fid, '%d,%d,%.6f,%.6f,%.6f\n', k, m, ad, ms, ld);
    fflush(fid);
  end
end
fclose(fid);
end
