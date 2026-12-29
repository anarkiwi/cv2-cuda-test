FROM nvidia/cuda:13.5.1-cudnn-devel-ubuntu24.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
  build-essential ca-certificates cmake git pkg-config python3-dev python3-numpy \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /src
ARG OPENCV_VERSION=4.14.0
RUN git clone --depth 1 --branch "$OPENCV_VERSION" https://github.com/opencv/opencv && \
  git clone --depth 1 --branch "$OPENCV_VERSION" https://github.com/opencv/opencv_contrib

# Compile native code for the target GPU and keep PTX for newer devices.
ARG CUDA_ARCH_BIN=7.5
RUN cmake -S opencv -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENCV_EXTRA_MODULES_PATH=/src/opencv_contrib/modules \
  -DBUILD_LIST=core,imgproc,cudev,cudaarithm,cudaimgproc,python3 \
  -DPYTHON3_EXECUTABLE=/usr/bin/python3 \
  -DWITH_CUDA=ON -DWITH_CUBLAS=ON \
  -DCUDA_ARCH_BIN="$CUDA_ARCH_BIN" -DCUDA_ARCH_PTX=7.5 \
  -DWITH_IPP=OFF -DWITH_ITT=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF && \
  cmake --build build --parallel 2 && \
  DESTDIR=/stage cmake --install build

FROM nvidia/cuda:13.5.1-cudnn-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
  python3-numpy libpython3.12t64 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /stage/usr/local/ /usr/local/
RUN ldconfig
WORKDIR /root
COPY run_rand.py run_rand.py
ENTRYPOINT ["./run_rand.py"]
# docker build -f Dockerfile . -t testit && time docker run --gpus=all -ti testit
