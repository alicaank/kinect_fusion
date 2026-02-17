#include "KinectFusionConfig.cuh"

namespace kf {

// ============================================================================
// ICP Pose Estimation CUDA Kernel
//
// KinectFusion paper Section 3.5: Point-to-plane ICP with projective 
// data association. Each thread processes one pixel from the current frame,
// projects it into the model frame to find correspondence, then builds
// a 7-element row of the linear system:
//   row = [s×n, n, n·(d-s)]
// which contributes to the 6×6 normal equation A^T A x = A^T b.
//
// We reduce each row into 27 values: the upper triangle of the 6×7 matrix
//   [A^T A | A^T b]
// stored as 21 + 6 = 27 floats, plus 1 count = 28 total per block.
// ============================================================================

#define REDUCTION_SIZE 29  // 21 (upper triangle of A^TA) + 6 (A^Tb) + 1 (count) + 1 (error sum)

__device__ __forceinline__
void buildLinearSystem(float3 source_vertex, float3 source_normal,
                       float3 target_vertex, float3 target_normal,
                       float* row) {
    // Point-to-plane: minimize n^T (s - d)
    // Jacobian row = [s×n, n] and residual = n^T(d - s)

    float3 s_cross_n = cross(source_vertex, target_normal);
    row[0] = s_cross_n.x;
    row[1] = s_cross_n.y;
    row[2] = s_cross_n.z;
    row[3] = target_normal.x;
    row[4] = target_normal.y;
    row[5] = target_normal.z;
    row[6] = dot(target_normal, target_vertex - source_vertex);
}

// ============================================================================
// Per-pixel ICP kernel: projective data association + system building
// ============================================================================
__global__
void estimateKernel(const float3* __restrict__ frame_vertex_map,   // current frame (camera space)
                    const float3* __restrict__ frame_normal_map,   // current frame (camera space)
                    const float3* __restrict__ model_vertex_map,   // model prediction (world space)
                    const float3* __restrict__ model_normal_map,   // model prediction (world space)
                    int frame_width, int frame_height,
                    int model_width, int model_height,
                    GpuMat4 current_pose,          // current camera-to-world estimate (iteratively updated)
                    GpuMat4 raycast_pose_inv,      // FIXED world-to-camera from previous frame (for projection)
                    float fx_model, float fy_model,
                    float cx_model, float cy_model,
                    float distance_threshold,
                    float angle_threshold,
                    float* __restrict__ global_sum,  // output: REDUCTION_SIZE values
                    int n_pixels) {
    // Shared memory for block-level reduction
    __shared__ float shared_data[REDUCTION_SIZE * 32];  // One per warp

    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Initialize local accumulator
    float local_row[7];
    bool valid = false;

    if (x < frame_width && y < frame_height) {
        int idx = y * frame_width + x;
        float3 v_frame = frame_vertex_map[idx];
        float3 n_frame = frame_normal_map[idx];

        if (isValid(v_frame) && isValid(n_frame)) {
            // Transform source vertex and normal to world space
            float3 v_world = transformPoint(current_pose, v_frame);
            float3 n_world = rotateVector(current_pose, n_frame);

            // Project v_world into the model's camera (the PREVIOUS frame's camera)
            float3 v_cam = transformPoint(raycast_pose_inv, v_world);
            
            if (v_cam.z > 0.0f) {
                float u = fx_model * (v_cam.x / v_cam.z) + cx_model;
                float v = fy_model * (v_cam.y / v_cam.z) + cy_model;
                int ui = __float2int_rn(u);
                int vi = __float2int_rn(v);

                if (ui >= 0 && ui < model_width && vi >= 0 && vi < model_height) {
                    int model_idx = vi * model_width + ui;
                    float3 v_model = model_vertex_map[model_idx];
                    float3 n_model = model_normal_map[model_idx];

                    if (isValid(v_model) && isValid(n_model)) {
                        // Distance check
                        float3 diff = v_world - v_model;
                        float dist = norm(diff);

                        // Normal compatibility check
                        float cos_angle = dot(n_world, n_model);

                        if (dist < distance_threshold && cos_angle > angle_threshold) {
                            // Build linear system row
                            buildLinearSystem(v_world, n_world, v_model, n_model, local_row);
                            valid = true;
                        }
                    }
                }
            }
        }
    }

    // Warp-level reduction first, then block-level
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = (blockDim.x * blockDim.y + 31) / 32;

    // Each thread contributes to REDUCTION_SIZE values
    // Upper triangle of 6×6: indices 0..20 (21 values)
    // A^T b: indices 21..26 (6 values)
    // Count: index 27
    // Error sum: index 28

    float vals[REDUCTION_SIZE];
    for (int i = 0; i < REDUCTION_SIZE; i++) vals[i] = 0.0f;

    if (valid) {
        // Fill upper triangle of A^T A
        int k = 0;
        for (int i = 0; i < 6; i++) {
            for (int j = i; j < 6; j++) {
                vals[k++] = local_row[i] * local_row[j];
            }
        }
        // Fill A^T b
        for (int i = 0; i < 6; i++) {
            vals[21 + i] = local_row[i] * local_row[6];
        }
        vals[27] = 1.0f;  // count
        vals[28] = local_row[6] * local_row[6];  // squared residual
    }

    // Warp-level reduction using shuffle
    for (int offset = 16; offset > 0; offset >>= 1) {
        for (int i = 0; i < REDUCTION_SIZE; i++) {
            vals[i] += __shfl_down_sync(0xFFFFFFFF, vals[i], offset);
        }
    }

    // Lane 0 of each warp writes to shared memory
    if (lane_id == 0) {
        for (int i = 0; i < REDUCTION_SIZE; i++) {
            shared_data[warp_id * REDUCTION_SIZE + i] = vals[i];
        }
    }
    __syncthreads();

    // First warp reduces across warps
    if (warp_id == 0 && lane_id < num_warps) {
        for (int i = 0; i < REDUCTION_SIZE; i++) {
            vals[i] = shared_data[lane_id * REDUCTION_SIZE + i];
        }
    } else {
        for (int i = 0; i < REDUCTION_SIZE; i++) vals[i] = 0.0f;
    }

    if (warp_id == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int i = 0; i < REDUCTION_SIZE; i++) {
                vals[i] += __shfl_down_sync(0xFFFFFFFF, vals[i], offset);
            }
        }

        // Lane 0 atomically adds to global sum
        if (lane_id == 0) {
            for (int i = 0; i < REDUCTION_SIZE; i++) {
                atomicAdd(&global_sum[i], vals[i]);
            }
        }
    }
}

// ============================================================================
// Host wrapper: single-level ICP step
// Returns the 6×6 system (A, b) and correspondence count
// ============================================================================
void estimateStep(const float3* d_frame_vertices,
                  const float3* d_frame_normals,
                  const float3* d_model_vertices,
                  const float3* d_model_normals,
                  int frame_width, int frame_height,
                  int model_width, int model_height,
                  const GpuMat4& current_pose,
                  const GpuMat4& raycast_pose_inv,
                  const CameraParameters& model_cam,
                  float distance_threshold,
                  float angle_threshold,
                  float* h_result) {  // host array of REDUCTION_SIZE floats
    // Persistent device buffer — allocated once, reused across all ICP calls
    static float* d_global_sum = nullptr;
    if (!d_global_sum) {
        CUDA_CHECK(cudaMalloc(&d_global_sum, REDUCTION_SIZE * sizeof(float)));
    }
    CUDA_CHECK(cudaMemset(d_global_sum, 0, REDUCTION_SIZE * sizeof(float)));

    dim3 block(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid((frame_width + block.x - 1) / block.x,
              (frame_height + block.y - 1) / block.y);

    estimateKernel<<<grid, block>>>(
        d_frame_vertices, d_frame_normals,
        d_model_vertices, d_model_normals,
        frame_width, frame_height,
        model_width, model_height,
        current_pose, raycast_pose_inv,
        model_cam.fx, model_cam.fy, model_cam.cx, model_cam.cy,
        distance_threshold, angle_threshold,
        d_global_sum,
        frame_width * frame_height
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(h_result, d_global_sum,
                          REDUCTION_SIZE * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

} // namespace kf
