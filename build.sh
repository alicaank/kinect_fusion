#!/bin/bash
# Build KinectFusion CUDA
# Usage: ./build.sh [Release|Debug]

set -e

BUILD_TYPE="${1:-Release}"
BUILD_DIR="build"

# Ensure CUDA is in PATH
if ! command -v nvcc &> /dev/null; then
    for cuda_dir in /usr/local/cuda /usr/local/cuda-12.6 /usr/local/cuda-12.*; do
        if [ -f "${cuda_dir}/bin/nvcc" ]; then
            export PATH="${cuda_dir}/bin:${PATH}"
            break
        fi
    done
fi

echo "=== Building KinectFusion (${BUILD_TYPE}) ==="

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" ..
make -j"$(nproc)"

echo ""
echo "Build complete! Binary: ${BUILD_DIR}/kinect_fusion"
echo "Run with:  cd ${BUILD_DIR} && ./kinect_fusion --dataset /path/to/rgbd_dataset_freiburg1_xyz/"