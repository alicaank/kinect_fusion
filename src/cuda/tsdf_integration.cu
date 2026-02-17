#include "KinectFusionConfig.cuh"

namespace kf {

// ============================================================================
// TSDF integration kernel (projective, KinectFusion paper Section 3.3)
//
// For each voxel:
//   1. Project to image plane via camera pose
//   2. Compute projective SDF with lambda correction
//   3. Weighted running average into short2 (TSDF, weight)
// ============================================================================
__global__
void integrateKernel(short2* __restrict__ tsdf_volume,
                     const float* __restrict__ depth_map,
                     int image_width, int image_height,
                     GpuMat4 world_to_camera,
                     float fx, float fy, float cx, float cy,
                     int3 volume_size,
                     float voxel_scale,
                     float3 volume_offset,
                     float truncation_dist,
                     float max_weight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= volume_size.x || y >= volume_size.y) return;

    for (int z = 0; z < volume_size.z; z++) {
        // Voxel center in world coordinates
        float3 voxel_world = make_float3(
            volume_offset.x + (x + 0.5f) * voxel_scale,
            volume_offset.y + (y + 0.5f) * voxel_scale,
            volume_offset.z + (z + 0.5f) * voxel_scale
        );

        // Transform to camera coordinates
        float3 voxel_cam = transformPoint(world_to_camera, voxel_world);

        // Must be in front of camera
        if (voxel_cam.z <= 0.0f) continue;

        // Project to image plane
        float u = fx * (voxel_cam.x / voxel_cam.z) + cx;
        float v = fy * (voxel_cam.y / voxel_cam.z) + cy;

        int ui = __float2int_rn(u);
        int vi = __float2int_rn(v);

        if (ui < 0 || ui >= image_width || vi < 0 || vi >= image_height)
            continue;

        float measured_depth = depth_map[vi * image_width + ui];
        if (measured_depth <= 0.0f || isnan(measured_depth)) continue;

        // Reject noisy far-away depth measurements
        if (measured_depth > 3.0f) continue;

        // Projective SDF with lambda correction (KinectFusion paper)
        float lambda_x = (ui - cx) / fx;
        float lambda_y = (vi - cy) / fy;
        float lambda = sqrtf(lambda_x * lambda_x + lambda_y * lambda_y + 1.0f);

        float sdf = (-1.0f) * ((1.0f / lambda) * norm(voxel_cam) - measured_depth);

        // Skip voxels too far behind the surface
        if (sdf < -truncation_dist) continue;

        // Clamp TSDF to [-1, 1]
        float tsdf_val = fminf(1.0f, sdf / truncation_dist);

        // Constant weight per KinectFusion paper Section 3.3
        float w_new = 1.0f;

        // Read current voxel
        int linear_idx = x + volume_size.x * (y + volume_size.y * z);
        short2 current = tsdf_volume[linear_idx];

        float tsdf_old = static_cast<float>(current.x) / 32767.0f;
        float w_old = static_cast<float>(current.y);

        // Weighted running average
        float w_combined = w_old + w_new;
        float tsdf_new = (tsdf_old * w_old + tsdf_val * w_new) / w_combined;
        w_combined = fminf(w_combined, max_weight);

        // Store back as short2
        tsdf_volume[linear_idx] = make_short2(
            __float2int_rn(tsdf_new * 32767.0f),
            __float2int_rn(w_combined)
        );
    }
}

// ============================================================================
// Host wrapper
// ============================================================================
void integrateVolume(GpuVolume& volume,
                     const float* d_depth_map,
                     int image_width, int image_height,
                     const GpuMat4& camera_to_world,
                     float fx, float fy, float cx, float cy,
                     float truncation_dist) {
    // Compute world-to-camera on host
    // We pass camera_to_world and invert it here
    // Since we store column-major, we can build world_to_camera by inverting
    // the rotation (transpose) and adjusting translation

    // Build world_to_camera from camera_to_world
    GpuMat4 w2c;
    // Rotation transpose
    w2c(0,0) = camera_to_world(0,0); w2c(0,1) = camera_to_world(1,0); w2c(0,2) = camera_to_world(2,0);
    w2c(1,0) = camera_to_world(0,1); w2c(1,1) = camera_to_world(1,1); w2c(1,2) = camera_to_world(2,1);
    w2c(2,0) = camera_to_world(0,2); w2c(2,1) = camera_to_world(1,2); w2c(2,2) = camera_to_world(2,2);
    // Translation: -R^T * t
    float tx = camera_to_world(0,3), ty = camera_to_world(1,3), tz = camera_to_world(2,3);
    w2c(0,3) = -(w2c(0,0)*tx + w2c(0,1)*ty + w2c(0,2)*tz);
    w2c(1,3) = -(w2c(1,0)*tx + w2c(1,1)*ty + w2c(1,2)*tz);
    w2c(2,3) = -(w2c(2,0)*tx + w2c(2,1)*ty + w2c(2,2)*tz);
    w2c(3,0) = 0; w2c(3,1) = 0; w2c(3,2) = 0; w2c(3,3) = 1;

    dim3 block(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid((volume.volume_size.x + block.x - 1) / block.x,
              (volume.volume_size.y + block.y - 1) / block.y);

    integrateKernel<<<grid, block>>>(
        volume.tsdf, d_depth_map,
        image_width, image_height,
        w2c,
        fx, fy, cx, cy,
        volume.volume_size, volume.voxel_scale, volume.offset,
        truncation_dist, MAX_WEIGHT
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace kf
