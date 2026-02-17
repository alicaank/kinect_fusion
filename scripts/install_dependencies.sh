#!/bin/bash
# Install all system dependencies for KinectFusion CUDA
# Tested on Ubuntu 20.04 / 22.04
# Usage: sudo ./scripts/install_dependencies.sh

set -e

echo "=== Installing KinectFusion dependencies ==="

apt-get update
apt-get install -y \
    build-essential \
    cmake \
    libeigen3-dev \
    libopencv-dev \
    libfreeimage-dev \
    libglfw3-dev \
    libglew-dev \
    git

echo ""
echo "=== System dependencies installed ==="
echo ""
echo "You also need:"
echo "  1. NVIDIA CUDA Toolkit (>= 10.0): https://developer.nvidia.com/cuda-toolkit"
echo "  2. cxxopts (header-only): git clone https://github.com/jarro2783/cxxopts.git ../Libs/cxxopts"
echo ""
echo "Then build with: ./build.sh"
