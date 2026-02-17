#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

// ============================================================================
// CUDA error checking
// ============================================================================
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err));                                \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

// ============================================================================
// Volume configuration
// ============================================================================
namespace kf {

// TSDF truncation distance (meters) — will be set at runtime
constexpr float DEFAULT_TRUNCATION = 0.04f;
constexpr float MAX_WEIGHT = 128.0f;

// Number of pyramid levels for coarse-to-fine ICP
constexpr int NUM_LEVELS = 3;

// ICP iterations per pyramid level (coarse to fine: level 2, 1, 0)
constexpr int ICP_ITERATIONS[NUM_LEVELS] = {4, 8, 15};

// Distance and angle thresholds for ICP correspondence rejection
// Per-level thresholds: coarser levels use wider search
constexpr float DISTANCE_THRESHOLD[NUM_LEVELS] = {0.05f, 0.1f, 0.2f};   // meters (level 0, 1, 2)
constexpr float ANGLE_THRESHOLD = 0.9397f;       // cos(20°) ≈ 0.940

// Block sizes for CUDA kernels
constexpr int BLOCK_SIZE_X = 32;
constexpr int BLOCK_SIZE_Y = 32;

// ============================================================================
// Camera intrinsics (supports pyramid levels)
// ============================================================================
struct CameraParameters {
    float fx, fy, cx, cy;
    int width, height;

    __host__ __device__
    CameraParameters() : fx(0), fy(0), cx(0), cy(0), width(0), height(0) {}

    __host__ __device__
    CameraParameters(float fx, float fy, float cx, float cy, int w, int h)
        : fx(fx), fy(fy), cx(cx), cy(cy), width(w), height(h) {}

    // Get camera parameters at a given pyramid level (0 = full resolution)
    __host__ __device__
    CameraParameters level(int l) const {
        if (l == 0) return *this;
        float scale = 1.0f / (1 << l);  // 0.5 for level 1, 0.25 for level 2
        return CameraParameters(
            fx * scale, fy * scale,
            (cx + 0.5f) * scale - 0.5f,
            (cy + 0.5f) * scale - 0.5f,
            width >> l, height >> l
        );
    }
};

// ============================================================================
// GPU frame data — holds depth, vertex, and normal maps at each pyramid level
// ============================================================================
struct GpuFrame {
    // Per-level data: depth (float), vertex map (float3), normal map (float3)
    float* depth[NUM_LEVELS];
    float3* vertex_map[NUM_LEVELS];
    float3* normal_map[NUM_LEVELS];

    void allocate(const CameraParameters& cam) {
        for (int l = 0; l < NUM_LEVELS; l++) {
            CameraParameters lp = cam.level(l);
            int n = lp.width * lp.height;
            CUDA_CHECK(cudaMalloc(&depth[l], n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&vertex_map[l], n * sizeof(float3)));
            CUDA_CHECK(cudaMalloc(&normal_map[l], n * sizeof(float3)));
        }
    }

    void free() {
        for (int l = 0; l < NUM_LEVELS; l++) {
            if (depth[l]) cudaFree(depth[l]);
            if (vertex_map[l]) cudaFree(vertex_map[l]);
            if (normal_map[l]) cudaFree(normal_map[l]);
            depth[l] = nullptr;
            vertex_map[l] = nullptr;
            normal_map[l] = nullptr;
        }
    }
};

// ============================================================================
// GPU model data — ray-cast prediction (vertex + normal maps in world space)
// ============================================================================
struct GpuModel {
    float3* vertex_map[NUM_LEVELS];
    float3* normal_map[NUM_LEVELS];

    void allocate(const CameraParameters& cam) {
        for (int l = 0; l < NUM_LEVELS; l++) {
            CameraParameters lp = cam.level(l);
            int n = lp.width * lp.height;
            CUDA_CHECK(cudaMalloc(&vertex_map[l], n * sizeof(float3)));
            CUDA_CHECK(cudaMalloc(&normal_map[l], n * sizeof(float3)));
        }
    }

    void free() {
        for (int l = 0; l < NUM_LEVELS; l++) {
            if (vertex_map[l]) cudaFree(vertex_map[l]);
            if (normal_map[l]) cudaFree(normal_map[l]);
            vertex_map[l] = nullptr;
            normal_map[l] = nullptr;
        }
    }
};

// ============================================================================
// GPU TSDF volume  — stores TSDF value and weight as short2
// Each voxel:  short2.x = TSDF * 32767,  short2.y = weight (integer)
// ============================================================================
struct GpuVolume {
    short2* tsdf;          // Device pointer to voxel grid (linearized)
    int3 volume_size;      // Width, height, depth in voxels
    float voxel_scale;     // Size of a single voxel in meters
    float3 offset;         // World-space origin of volume

    void allocate(int w, int h, int d, float vs, float ox, float oy, float oz) {
        volume_size = make_int3(w, h, d);
        voxel_scale = vs;
        offset = make_float3(ox, oy, oz);
        size_t total = (size_t)w * h * d;
        CUDA_CHECK(cudaMalloc(&tsdf, total * sizeof(short2)));
        // Initialize TSDF to 1.0 (32767) and weight to 0
        std::vector<short2> init(total, make_short2(32767, 0));
        CUDA_CHECK(cudaMemcpy(tsdf, init.data(), total * sizeof(short2),
                              cudaMemcpyHostToDevice));
    }

    void free() {
        if (tsdf) cudaFree(tsdf);
        tsdf = nullptr;
    }

    void reset() {
        size_t total = (size_t)volume_size.x * volume_size.y * volume_size.z;
        std::vector<short2> init(total, make_short2(32767, 0));
        CUDA_CHECK(cudaMemcpy(tsdf, init.data(), total * sizeof(short2),
                              cudaMemcpyHostToDevice));
    }
};

// ============================================================================
// Pose (4x4 matrix stored as float array) — device-compatible
// ============================================================================
struct GpuMat4 {
    float data[16];  // Column-major (to match Eigen defaults)

    __host__ __device__
    float& operator()(int row, int col) { return data[col * 4 + row]; }
    __host__ __device__
    float operator()(int row, int col) const { return data[col * 4 + row]; }
};

// Helper: convert Eigen Matrix4f to GpuMat4
inline GpuMat4 eigenToGpuMat4(const float* eigenData) {
    GpuMat4 m;
    // Eigen stores column-major by default
    for (int i = 0; i < 16; i++) m.data[i] = eigenData[i];
    return m;
}

// ============================================================================
// Inline device helpers
// ============================================================================
__device__ __forceinline__
float3 make_float3_from(float x, float y, float z) {
    return make_float3(x, y, z);
}

__device__ __forceinline__
float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__
float3 cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ __forceinline__
float norm(float3 v) {
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

__device__ __forceinline__
float3 normalize(float3 v) {
    float n = norm(v);
    if (n < 1e-8f) return make_float3(0, 0, 0);
    float inv = 1.0f / n;
    return make_float3(v.x * inv, v.y * inv, v.z * inv);
}

__device__ __forceinline__
float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__
float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__
float3 operator*(float s, float3 v) {
    return make_float3(s * v.x, s * v.y, s * v.z);
}

__device__ __forceinline__
float3 operator*(float3 v, float s) {
    return make_float3(v.x * s, v.y * s, v.z * s);
}

__device__ __forceinline__
float3 operator-(float3 v) {
    return make_float3(-v.x, -v.y, -v.z);
}

// Transform a 3D point by a 4x4 matrix (rotation + translation)
__device__ __forceinline__
float3 transformPoint(const GpuMat4& m, float3 p) {
    return make_float3(
        m(0,0)*p.x + m(0,1)*p.y + m(0,2)*p.z + m(0,3),
        m(1,0)*p.x + m(1,1)*p.y + m(1,2)*p.z + m(1,3),
        m(2,0)*p.x + m(2,1)*p.y + m(2,2)*p.z + m(2,3)
    );
}

// Rotate a 3D vector by the 3x3 part of a 4x4 matrix
__device__ __forceinline__
float3 rotateVector(const GpuMat4& m, float3 v) {
    return make_float3(
        m(0,0)*v.x + m(0,1)*v.y + m(0,2)*v.z,
        m(1,0)*v.x + m(1,1)*v.y + m(1,2)*v.z,
        m(2,0)*v.x + m(2,1)*v.y + m(2,2)*v.z
    );
}

// NaN marker for invalid float3
__device__ __forceinline__
bool isValid(float3 v) {
    return !isnan(v.x) && !isnan(v.y) && !isnan(v.z);
}

__device__ __forceinline__
float3 invalidFloat3() {
    return make_float3(__int_as_float(0x7fffffff),
                       __int_as_float(0x7fffffff),
                       __int_as_float(0x7fffffff));
}

} // namespace kf
