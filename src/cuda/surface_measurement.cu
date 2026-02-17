#include "KinectFusionConfig.cuh"

namespace kf {

// ============================================================================
// Bilateral filter kernel (true bilateral, not bilinear)
// ============================================================================
__global__
void bilateralFilterKernel(const float* __restrict__ src,
                           float* __restrict__ dst,
                           int width, int height,
                           float sigma_spatial, float sigma_depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float center_depth = src[idx];

    if (center_depth <= 0.0f || isnan(center_depth)) {
        dst[idx] = 0.0f;
        return;
    }

    const int radius = 2;  // 5x5 kernel
    const float inv_sigma_s2 = -0.5f / (sigma_spatial * sigma_spatial);
    const float inv_sigma_d2 = -0.5f / (sigma_depth * sigma_depth);

    float sum_weight = 0.0f;
    float sum_value = 0.0f;

    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float d = src[ny * width + nx];
            if (d <= 0.0f || isnan(d)) continue;

            float spatial_dist2 = (float)(dx * dx + dy * dy);
            float depth_diff = d - center_depth;
            float depth_dist2 = depth_diff * depth_diff;

            float w = expf(spatial_dist2 * inv_sigma_s2 + depth_dist2 * inv_sigma_d2);
            sum_weight += w;
            sum_value += w * d;
        }
    }

    dst[idx] = (sum_weight > 0.0f) ? (sum_value / sum_weight) : 0.0f;
}

// ============================================================================
// Depth pyramid downsampling kernel (block averaging, skip invalid)
// ============================================================================
__global__
void pyrDownDepthKernel(const float* __restrict__ src,
                        float* __restrict__ dst,
                        int srcWidth, int srcHeight,
                        int dstWidth, int dstHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstWidth || y >= dstHeight) return;

    // 5x5 Gaussian kernel centered on (2*x, 2*y) in source
    const int cx = 2 * x;
    const int cy = 2 * y;

    // Gaussian weights for 5x5 kernel (separable: 1/16 * [1,4,6,4,1])
    const float kernel[5] = {1.0f/16.0f, 4.0f/16.0f, 6.0f/16.0f, 4.0f/16.0f, 1.0f/16.0f};

    float sum = 0.0f;
    float weight = 0.0f;
    float center_depth = src[cy * srcWidth + cx];

    if (center_depth <= 0.0f) {
        dst[y * dstWidth + x] = 0.0f;
        return;
    }

    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            int sx = cx + dx;
            int sy = cy + dy;
            if (sx < 0 || sx >= srcWidth || sy < 0 || sy >= srcHeight) continue;

            float d = src[sy * srcWidth + sx];
            if (d <= 0.0f) continue;

            // Reject if depth differs too much from center (3cm threshold)
            if (fabsf(d - center_depth) > 0.03f) continue;

            float w = kernel[dy + 2] * kernel[dx + 2];
            sum += w * d;
            weight += w;
        }
    }

    dst[y * dstWidth + x] = (weight > 0.0f) ? (sum / weight) : 0.0f;
}

// ============================================================================
// Compute vertex map: back-project depth to 3D camera-space points
// ============================================================================
__global__
void computeVertexMapKernel(const float* __restrict__ depth,
                            float3* __restrict__ vertex_map,
                            int width, int height,
                            float fx, float fy, float cx, float cy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float d = depth[idx];

    if (d <= 0.0f || isnan(d)) {
        vertex_map[idx] = invalidFloat3();
        return;
    }

    // Pinhole back-projection
    vertex_map[idx] = make_float3(
        (x - cx) / fx * d,
        (y - cy) / fy * d,
        d
    );
}

// ============================================================================
// Compute normal map from vertex map using central differences
// ============================================================================
__global__
void computeNormalMapKernel(const float3* __restrict__ vertex_map,
                            float3* __restrict__ normal_map,
                            int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    if (x == 0 || x >= width - 1 || y == 0 || y >= height - 1) {
        normal_map[idx] = invalidFloat3();
        return;
    }

    float3 left  = vertex_map[y * width + (x - 1)];
    float3 right = vertex_map[y * width + (x + 1)];
    float3 up    = vertex_map[(y - 1) * width + x];
    float3 down  = vertex_map[(y + 1) * width + x];

    if (!isValid(left) || !isValid(right) || !isValid(up) || !isValid(down)) {
        normal_map[idx] = invalidFloat3();
        return;
    }

    float3 dx = right - left;
    float3 dy = down - up;
    float3 n = cross(dy, dx);
    float len = norm(n);

    if (len < 1e-6f) {
        normal_map[idx] = invalidFloat3();
        return;
    }

    normal_map[idx] = n * (1.0f / len);
}

// ============================================================================
// Downsample vertex map (subsample every 2nd pixel)
// ============================================================================
__global__
void pyrDownFloat3Kernel(const float3* __restrict__ src,
                         float3* __restrict__ dst,
                         int srcWidth, int srcHeight,
                         int dstWidth, int dstHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstWidth || y >= dstHeight) return;

    int sx = 2 * x;
    int sy = 2 * y;
    if (sx >= srcWidth || sy >= srcHeight) {
        dst[y * dstWidth + x] = invalidFloat3();
        return;
    }

    dst[y * dstWidth + x] = src[sy * srcWidth + sx];
}

// ============================================================================
// Host wrappers
// ============================================================================

void surfaceMeasurement(GpuFrame& frame, const float* d_raw_depth,
                        const CameraParameters& cam) {
    // Level 0: bilateral filter on raw depth
    CameraParameters cam0 = cam.level(0);
    dim3 block(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid0((cam0.width + block.x - 1) / block.x,
               (cam0.height + block.y - 1) / block.y);

    bilateralFilterKernel<<<grid0, block>>>(
        d_raw_depth, frame.depth[0],
        cam0.width, cam0.height,
        4.5f,   // sigma_spatial (pixels)
        0.03f   // sigma_depth (meters)
    );
    CUDA_CHECK(cudaGetLastError());

    // Build vertex and normal maps for level 0
    computeVertexMapKernel<<<grid0, block>>>(
        frame.depth[0], frame.vertex_map[0],
        cam0.width, cam0.height,
        cam0.fx, cam0.fy, cam0.cx, cam0.cy
    );
    CUDA_CHECK(cudaGetLastError());

    computeNormalMapKernel<<<grid0, block>>>(
        frame.vertex_map[0], frame.normal_map[0],
        cam0.width, cam0.height
    );
    CUDA_CHECK(cudaGetLastError());

    // Build pyramid: levels 1 and 2
    for (int l = 1; l < NUM_LEVELS; l++) {
        CameraParameters cam_prev = cam.level(l - 1);
        CameraParameters cam_l = cam.level(l);

        dim3 grid_l((cam_l.width + block.x - 1) / block.x,
                    (cam_l.height + block.y - 1) / block.y);

        // Downsample depth
        pyrDownDepthKernel<<<grid_l, block>>>(
            frame.depth[l - 1], frame.depth[l],
            cam_prev.width, cam_prev.height,
            cam_l.width, cam_l.height
        );
        CUDA_CHECK(cudaGetLastError());

        // Compute vertex map at this level
        computeVertexMapKernel<<<grid_l, block>>>(
            frame.depth[l], frame.vertex_map[l],
            cam_l.width, cam_l.height,
            cam_l.fx, cam_l.fy, cam_l.cx, cam_l.cy
        );
        CUDA_CHECK(cudaGetLastError());

        // Compute normal map at this level
        computeNormalMapKernel<<<grid_l, block>>>(
            frame.vertex_map[l], frame.normal_map[l],
            cam_l.width, cam_l.height
        );
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace kf
