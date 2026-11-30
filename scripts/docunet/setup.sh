#!/usr/bin/env bash
# Chuẩn bị code đánh giá DocUNet: lấy eval_code của UVDoc, vá cho Octave, biên dịch mex.
# Chạy từ gốc project: bash scripts/docunet/setup.sh
set -euo pipefail
D=data/public/docunet
docker build -q -t docunet-octave scripts/docunet
[ -d $D/uvdoc_repo ] || git clone -q --depth 1 https://github.com/tanguymagne/UVDoc.git $D/uvdoc_repo
rm -rf $D/eval_octave && cp -r $D/uvdoc_repo/eval/eval_code $D/eval_octave
# demo.m trùng tên hàm có sẵn của Octave; không cần cho đánh giá.
rm -f $D/eval_octave/SIFTflow/demo.m $D/eval_octave/SIFTflow/*/*.mex*
sed -i "s/imfilter(pyrd(i-1).im\([12]\),fspecial('gaussian',5,0.67),'same','replicate')/imfilter_nd(pyrd(i-1).im\1,fspecial('gaussian',5,0.67))/" \
  $D/eval_octave/SIFTflow/SIFTflowc2f.m
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD/$D/eval_octave/SIFTflow:/work" docunet-octave bash -c \
  "cd mexDenseSIFT && mkoctfile --mex -O2 mexDenseSIFT.cpp Matrix.cpp Vector.cpp && \
   cd ../mexDiscreteFlow && mkoctfile --mex -O2 mexDiscreteFlow.cpp BPFlow.cpp Stochastic.cpp"
echo "ready: $D/eval_octave"
