#!/bin/bash
# Download TUM RGB-D freiburg1_xyz dataset
# Usage: ./scripts/download_dataset.sh [output_dir]

set -e

DATA_DIR="${1:-Data}"
DATASET_URL="https://vision.in.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"
DATASET_NAME="rgbd_dataset_freiburg1_xyz"

if [ -d "${DATA_DIR}/${DATASET_NAME}" ]; then
    echo "Dataset already exists at ${DATA_DIR}/${DATASET_NAME}"
    exit 0
fi

echo "=== Downloading TUM RGB-D freiburg1_xyz dataset ==="
mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

wget --progress=bar:force "${DATASET_URL}"
echo "Extracting..."
tar xzf "${DATASET_NAME}.tgz"
rm -f "${DATASET_NAME}.tgz"

echo ""
echo "Dataset ready at ${DATA_DIR}/${DATASET_NAME}/"
echo "Run with: cd build && ./kinect_fusion --dataset ../${DATA_DIR}/${DATASET_NAME}/"
