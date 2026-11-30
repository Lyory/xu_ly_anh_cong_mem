# Octave + image package để chạy code đánh giá DocUNet (SIFT-flow, MS-SSIM) không cần MATLAB.
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        octave octave-image liboctave-dev g++ make && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /work
