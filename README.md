# KinectFusion CUDA

A real-time 3D reconstruction system implementing the [KinectFusion](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ismar2011.pdf) algorithm (Newcombe et al., ISMAR 2011) with CUDA acceleration and a live Dear ImGui visualization dashboard.

```mermaid
graph LR
    A["Depth Frame"] --> B["1. Surface<br/>Measurement"]
    B --> C["2. Pose Estimation<br/>(ICP)"]
    C --> D["3. TSDF<br/>Integration"]
    D --> E["4. Raycasting"]
    E -->|"Model Prediction"| C
    D --> F["TSDF Volume"]
    F --> E
    F --> G["Marching Cubes<br/>→ Mesh Export"]

    style A fill:#4a9eff,stroke:#2a7edd,color:white
    style B fill:#34a853,stroke:#1e8e3e,color:white
    style C fill:#fbbc04,stroke:#e8a000,color:black
    style D fill:#ea4335,stroke:#c5221f,color:white
    style E fill:#9334e6,stroke:#7627bb,color:white
    style F fill:#555,stroke:#333,color:white
    style G fill:#555,stroke:#333,color:white
```

## Algorithm Overview

KinectFusion fuses a stream of depth images into a dense 3D model in real-time through four GPU-accelerated pipeline stages executed every frame:

### 1. Surface Measurement
Converts each raw depth frame into a 3-level Gaussian pyramid of **vertex maps** and **normal maps** in camera space. A bilateral filter is applied at the finest level to suppress depth noise while preserving edges.

### 2. Pose Estimation (ICP)
Aligns the current depth frame to the existing 3D model using **coarse-to-fine point-to-plane ICP** with projective data association. At each pyramid level, the CUDA kernel:
- Transforms frame vertices to world space using the current pose estimate
- Projects them into the model's camera frame to find correspondences
- Builds a 6x6 linear system (normal equations) via parallel reduction
- Solves for the rigid-body increment on the CPU using Eigen's LDLT decomposition
- Updates the pose with a left-increment (Rodrigues rotation + translation)

Convergence is checked per-iteration; SVD re-orthogonalization prevents numerical drift in the rotation matrix.

### 3. TSDF Integration
Integrates the depth measurement into a **Truncated Signed Distance Function** (TSDF) volume stored as `short2` (16-bit TSDF + 16-bit weight) for memory efficiency. Each voxel stores the running weighted average of signed distance observations, clipped to a truncation distance. A projective TSDF update with lambda correction ensures geometrically correct fusion.

### 4. Raycasting
Casts rays from the estimated camera pose through the TSDF volume to synthesize the current model prediction (vertex + normal maps). Zero-crossings are detected by front-to-back traversal with sub-voxel interpolation, and surface normals are computed from the TSDF gradient via central differences. The result serves as the **model frame** for the next ICP iteration.

### Mesh Extraction
At the end of processing, the TSDF is converted into a triangle mesh using the **Marching Cubes** algorithm and exported as an OFF file.

## Features

- **Full GPU pipeline**: All four stages run as CUDA kernels — no CPU-GPU round-trips except for the 6x6 ICP solve
- **Real-time GUI**: Dear ImGui dashboard showing color image, depth map, raycast model, 3D point cloud, trajectory plot, and per-stage timing
- **Tracking recovery**: Automatic recovery from ICP failures by reverting to the last known good pose
- **Trajectory output**: Exports estimated camera trajectory in TUM format for ATE/RPE evaluation
- **Configurable**: Volume size, resolution, truncation distance, ICP parameters all adjustable via command-line

## Quick Start

```bash
# 1. Clone
git clone --recursive https://github.com/YOUR_USERNAME/kinect_fusion.git
cd kinect_fusion

# 2. Install dependencies (Ubuntu/Debian)
sudo ./scripts/install_dependencies.sh
git clone https://github.com/jarro2783/cxxopts.git ../Libs/cxxopts

# 3. Build
./build.sh

# 4. Download a dataset
./scripts/download_dataset.sh

# 5. Run
cd build && ./kinect_fusion
```

## Dependencies

| Library | Purpose | Install |
|---------|---------|---------|
| **CUDA** (>= 10.0) | GPU acceleration | [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) |
| **Eigen3** | Linear algebra | `sudo apt install libeigen3-dev` |
| **OpenCV** | Image I/O | `sudo apt install libopencv-dev` |
| **FreeImage** | Depth image loading | `sudo apt install libfreeimage-dev` |
| **GLFW3** | Window management | `sudo apt install libglfw3-dev` |
| **GLEW** | OpenGL extensions | `sudo apt install libglew-dev` |
| **cxxopts** | CLI argument parsing | `git clone https://github.com/jarro2783/cxxopts.git ../Libs/cxxopts` |
| **Dear ImGui** | GUI (vendored submodule) | Included — use `git clone --recursive` |

Install everything at once:

```bash
sudo ./scripts/install_dependencies.sh
```

## Build

```bash
./build.sh            # Release build (default)
./build.sh Debug      # Debug build
```

Or manually:

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
```

### GPU Architecture

CMake auto-detects your GPU architecture. To target a specific architecture:

```bash
cmake -DCMAKE_CUDA_ARCHITECTURES=86 ..   # e.g., RTX 3080
```

## Dataset

Download a [TUM RGB-D benchmark](https://vision.in.tum.de/data/datasets/rgbd-dataset) sequence:

```bash
./scripts/download_dataset.sh          # Downloads freiburg1_xyz (~0.4 GB)
```

Or manually:

```bash
mkdir -p Data && cd Data
wget https://vision.in.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz
tar xzf rgbd_dataset_freiburg1_xyz.tgz
cd ..
```

## Usage

```bash
cd build
./kinect_fusion --dataset /path/to/rgbd_dataset_freiburg1_xyz/
```

### Command-line Options

| Flag | Description | Default |
|------|-------------|---------|
| `-d, --dataset` | Path to TUM RGB-D dataset directory | `../Data/rgbd_dataset_freiburg1_xyz/` |
| `-o, --output` | Output filename prefix | `mesh_` |
| `-s, --stopAfterFrame` | Number of frames to process | `798` |
| `--dx, --dy, --dz` | TSDF volume origin offset (meters) | `-1.5, -1.5, 0.5` |
| `--size` | TSDF volume side length (meters) | `3.0` |
| `-r, --resolution` | TSDF volume resolution (voxels per axis) | `512` |
| `--nogui` | Headless mode (no visualization window) | off |

### Examples

```bash
# Default: full dataset with GUI
./kinect_fusion --dataset ../Data/rgbd_dataset_freiburg1_xyz/

# Headless batch processing
./kinect_fusion --dataset ../Data/rgbd_dataset_freiburg1_xyz/ --nogui

# Custom volume (4m cube, 256^3)
./kinect_fusion --dataset ../Data/rgbd_dataset_freiburg1_xyz/ --size 4.0 -r 256

# First 100 frames only
./kinect_fusion --dataset ../Data/rgbd_dataset_freiburg1_xyz/ -s 100
```

### GUI Controls

| Key | Action |
|-----|--------|
| **Space** | Pause / Resume |
| **N** | Step one frame |
| **E** | Export mesh |
| Mouse drag (3D view) | Orbit camera |
| Scroll (3D view) | Zoom |

## Output

| File | Description |
|------|-------------|
| `mesh_tsdf_volume_N.off` | Triangle mesh extracted at frame N (Marching Cubes) |
| `mesh_estimated_trajectory.txt` | Estimated camera trajectory in TUM format |

### Trajectory Evaluation

The output trajectory can be evaluated against the ground truth using the [TUM evaluation tools](https://vision.in.tum.de/data/datasets/rgbd-dataset/tools):

```bash
python evaluate_ate.py groundtruth.txt mesh_estimated_trajectory.txt --plot ate.png
```

## Project Structure

```
kinect_fusion/
├── CMakeLists.txt                   # Build system (CUDA + C++)
├── build.sh                         # One-command build script
├── README.md
├── scripts/
│   ├── install_dependencies.sh      # Install all system packages
│   └── download_dataset.sh          # Download TUM RGB-D dataset
├── include/
│   ├── KinectFusionConfig.cuh       # GPU config, data structures, device helpers
│   ├── PoseEstimation.h             # Coarse-to-fine ICP host logic
│   ├── TSDFVolume.h                 # CPU-side TSDF + Marching Cubes export
│   ├── VirtualSensor.h              # TUM RGB-D dataset reader
│   ├── gui.h                        # Dear ImGui dashboard interface
│   ├── MarchingCubes.h              # Marching Cubes lookup tables + algorithm
│   ├── SimpleMesh.h                 # Triangle mesh container + OFF export
│   └── ...                          # Eigen wrappers, FreeImage helpers, etc.
├── src/
│   ├── main.cpp                     # Application entry point + main loop
│   ├── gui.cpp                      # ImGui + OpenGL rendering
│   ├── TSDFVolume.cpp               # TSDF download + Marching Cubes integration
│   ├── FreeImageHelper.cpp          # Image loading utilities
│   ├── Volume.cpp                   # CPU volume helpers
│   └── cuda/
│       ├── surface_measurement.cu   # Bilateral filter + depth pyramid + vertex/normal maps
│       ├── pose_estimation.cu       # ICP kernel: projective association + 6x6 system
│       ├── tsdf_integration.cu      # TSDF update kernel
│       └── raycasting.cu            # TSDF raycast + model pyramid generation
└── thirdparty/
    └── imgui/                       # Dear ImGui (git submodule)
```

## Performance

Tested on NVIDIA GeForce RTX 2060 with TUM freiburg1_xyz (798 frames, 640x480):

| Metric | Value |
|--------|-------|
| Tracking failures | 0 / 798 frames |
| ATE RMSE | 1.75 cm |
| ATE Max | 5.08 cm |

## References

- R. A. Newcombe et al., ["KinectFusion: Real-Time Dense Surface Mapping and Tracking"](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ismar2011.pdf), ISMAR 2011
- B. Curless and M. Levoy, "A Volumetric Method for Building Complex Models from Range Images", SIGGRAPH 1996
- W. E. Lorensen and H. E. Cline, "Marching Cubes: A High Resolution 3D Surface Construction Algorithm", SIGGRAPH 1987

## License

This project is for educational and research purposes.
