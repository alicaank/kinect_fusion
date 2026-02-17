#include "KinectFusionConfig.cuh"

namespace kf {

// ============================================================================
// Device helpers for TSDF volume access
// ============================================================================

// Read TSDF value from short2 volume (returns tsdf, weight)
__device__ __forceinline__
float2 readTSDF(const short2* __restrict__ volume,
                int x, int y, int z, int3 size) {
    if (x < 0 || x >= size.x || y < 0 || y >= size.y || z < 0 || z >= size.z)
        return make_float2(1.0f, 0.0f);
    int idx = x + size.x * (y + size.y * z);
    short2 v = volume[idx];
    return make_float2(static_cast<float>(v.x) / 32767.0f, static_cast<float>(v.y));
}

// Trilinear interpolation of TSDF at world position
__device__
float interpolateTSDF(const short2* __restrict__ volume,
                      float3 world_pos, int3 volume_size,
                      float voxel_scale, float3 volume_offset) {
    // Convert world position to continuous voxel coordinates
    float3 voxel_pos = make_float3(
        (world_pos.x - volume_offset.x) / voxel_scale - 0.5f,
        (world_pos.y - volume_offset.y) / voxel_scale - 0.5f,
        (world_pos.z - volume_offset.z) / voxel_scale - 0.5f
    );

    int x0 = __float2int_rd(voxel_pos.x);
    int y0 = __float2int_rd(voxel_pos.y);
    int z0 = __float2int_rd(voxel_pos.z);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    int z1 = z0 + 1;

    // Bounds check — if any neighbor is OOB, return nearest
    if (x0 < 0 || y0 < 0 || z0 < 0 ||
        x1 >= volume_size.x || y1 >= volume_size.y || z1 >= volume_size.z) {
        int cx = max(0, min(volume_size.x - 1, __float2int_rn(voxel_pos.x)));
        int cy = max(0, min(volume_size.y - 1, __float2int_rn(voxel_pos.y)));
        int cz = max(0, min(volume_size.z - 1, __float2int_rn(voxel_pos.z)));
        return readTSDF(volume, cx, cy, cz, volume_size).x;
    }

    float fx = voxel_pos.x - x0;
    float fy = voxel_pos.y - y0;
    float fz = voxel_pos.z - z0;

    // Read 8 corners
    float c000 = readTSDF(volume, x0, y0, z0, volume_size).x;
    float c100 = readTSDF(volume, x1, y0, z0, volume_size).x;
    float c010 = readTSDF(volume, x0, y1, z0, volume_size).x;
    float c110 = readTSDF(volume, x1, y1, z0, volume_size).x;
    float c001 = readTSDF(volume, x0, y0, z1, volume_size).x;
    float c101 = readTSDF(volume, x1, y0, z1, volume_size).x;
    float c011 = readTSDF(volume, x0, y1, z1, volume_size).x;
    float c111 = readTSDF(volume, x1, y1, z1, volume_size).x;

    float c00 = c000 * (1.0f - fx) + c100 * fx;
    float c10 = c010 * (1.0f - fx) + c110 * fx;
    float c01 = c001 * (1.0f - fx) + c101 * fx;
    float c11 = c011 * (1.0f - fx) + c111 * fx;

    float c0 = c00 * (1.0f - fy) + c10 * fy;
    float c1 = c01 * (1.0f - fy) + c11 * fy;

    return c0 * (1.0f - fz) + c1 * fz;
}

// AABB intersection test
__device__
bool intersectAABB(float3 origin, float3 dir,
                   float3 box_min, float3 box_max,
                   float& tmin, float& tmax) {
    tmin = -1e10f;
    tmax = 1e10f;

    // X
    if (fabsf(dir.x) > 1e-8f) {
        float t1 = (box_min.x - origin.x) / dir.x;
        float t2 = (box_max.x - origin.x) / dir.x;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
        tmin = fmaxf(tmin, t1);
        tmax = fminf(tmax, t2);
    } else if (origin.x < box_min.x || origin.x > box_max.x) {
        return false;
    }

    // Y
    if (fabsf(dir.y) > 1e-8f) {
        float t1 = (box_min.y - origin.y) / dir.y;
        float t2 = (box_max.y - origin.y) / dir.y;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
        tmin = fmaxf(tmin, t1);
        tmax = fminf(tmax, t2);
    } else if (origin.y < box_min.y || origin.y > box_max.y) {
        return false;
    }

    // Z
    if (fabsf(dir.z) > 1e-8f) {
        float t1 = (box_min.z - origin.z) / dir.z;
        float t2 = (box_max.z - origin.z) / dir.z;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
        tmin = fmaxf(tmin, t1);
        tmax = fminf(tmax, t2);
    } else if (origin.z < box_min.z || origin.z > box_max.z) {
        return false;
    }

    return tmax > 0.0f && tmin <= tmax;
}

// ============================================================================
// Raycast kernel: cast rays through TSDF, find zero-crossings,
// output world-space vertex and normal maps
// ============================================================================
__global__
void raycastKernel(const short2* __restrict__ tsdf_volume,
                   float3* __restrict__ vertex_map,
                   float3* __restrict__ normal_map,
                   int width, int height,
                   GpuMat4 camera_to_world,
                   float fx, float fy, float cx, float cy,
                   int3 volume_size,
                   float voxel_scale,
                   float3 volume_offset,
                   float truncation_dist) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    vertex_map[idx] = invalidFloat3();
    normal_map[idx] = invalidFloat3();

    // Camera origin in world space
    float3 origin = make_float3(camera_to_world(0,3),
                                camera_to_world(1,3),
                                camera_to_world(2,3));

    // Ray direction in camera space, then rotate to world space
    float3 cam_dir = make_float3((x - cx) / fx, (y - cy) / fy, 1.0f);
    float3 world_dir = rotateVector(camera_to_world, cam_dir);
    world_dir = normalize(world_dir);

    // Volume bounding box
    float3 box_min = volume_offset;
    float3 box_max = make_float3(
        volume_offset.x + volume_size.x * voxel_scale,
        volume_offset.y + volume_size.y * voxel_scale,
        volume_offset.z + volume_size.z * voxel_scale
    );

    float tmin, tmax;
    if (!intersectAABB(origin, world_dir, box_min, box_max, tmin, tmax))
        return;

    // Step size: half truncation or 1 voxel, whichever is smaller
    // Ensures sub-voxel precision for zero-crossing detection
    const float step_size = fminf(truncation_dist * 0.5f, voxel_scale);

    // Start slightly inside the volume
    float ray_length = fmaxf(tmin, 0.0f) + voxel_scale;
    if (ray_length >= tmax) return;

    float3 pos = origin + ray_length * world_dir;
    float tsdf_val = interpolateTSDF(tsdf_volume, pos,
                                     volume_size, voxel_scale, volume_offset);

    for (; ray_length < tmax; ray_length += step_size) {
        float3 next_pos = origin + (ray_length + step_size) * world_dir;
        float prev_tsdf = tsdf_val;
        tsdf_val = interpolateTSDF(tsdf_volume, next_pos,
                                   volume_size, voxel_scale, volume_offset);

        // Back-to-front crossing: hit back of surface, stop
        if (prev_tsdf < 0.0f && tsdf_val > 0.0f)
            break;

        // Front-to-back zero crossing: found surface!
        if (prev_tsdf > 0.0f && tsdf_val <= 0.0f) {
            // Interpolate exact crossing position
            float t_star = ray_length + step_size * prev_tsdf / (prev_tsdf - tsdf_val);
            float3 world_point = origin + t_star * world_dir;

            // Compute normal from TSDF gradient (central differences)
            float delta = voxel_scale;
            float3 dx_pos = make_float3(world_point.x + delta, world_point.y, world_point.z);
            float3 dx_neg = make_float3(world_point.x - delta, world_point.y, world_point.z);
            float3 dy_pos = make_float3(world_point.x, world_point.y + delta, world_point.z);
            float3 dy_neg = make_float3(world_point.x, world_point.y - delta, world_point.z);
            float3 dz_pos = make_float3(world_point.x, world_point.y, world_point.z + delta);
            float3 dz_neg = make_float3(world_point.x, world_point.y, world_point.z - delta);

            float gx = interpolateTSDF(tsdf_volume, dx_pos, volume_size, voxel_scale, volume_offset)
                      - interpolateTSDF(tsdf_volume, dx_neg, volume_size, voxel_scale, volume_offset);
            float gy = interpolateTSDF(tsdf_volume, dy_pos, volume_size, voxel_scale, volume_offset)
                      - interpolateTSDF(tsdf_volume, dy_neg, volume_size, voxel_scale, volume_offset);
            float gz = interpolateTSDF(tsdf_volume, dz_pos, volume_size, voxel_scale, volume_offset)
                      - interpolateTSDF(tsdf_volume, dz_neg, volume_size, voxel_scale, volume_offset);

            float3 grad = make_float3(gx, gy, gz);
            float grad_norm = norm(grad);
            if (grad_norm < 1e-6f) break;

            vertex_map[idx] = world_point;
            normal_map[idx] = grad * (1.0f / grad_norm);
            break;
        }
    }
}

// ============================================================================
// Host wrapper: raycast TSDF and build model prediction pyramids
// ============================================================================
void raycastTSDF(GpuModel& model,
                 const GpuVolume& volume,
                 const GpuMat4& camera_to_world,
                 const CameraParameters& cam,
                 float truncation_dist) {
    // Level 0: full-resolution raycast
    CameraParameters cam0 = cam.level(0);
    dim3 block(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid0((cam0.width + block.x - 1) / block.x,
               (cam0.height + block.y - 1) / block.y);

    raycastKernel<<<grid0, block>>>(
        volume.tsdf,
        model.vertex_map[0], model.normal_map[0],
        cam0.width, cam0.height,
        camera_to_world,
        cam0.fx, cam0.fy, cam0.cx, cam0.cy,
        volume.volume_size, volume.voxel_scale, volume.offset,
        truncation_dist
    );
    CUDA_CHECK(cudaGetLastError());

    // Build pyramid by subsampling vertex and normal maps
    for (int l = 1; l < NUM_LEVELS; l++) {
        CameraParameters cam_prev = cam.level(l - 1);
        CameraParameters cam_l = cam.level(l);

        dim3 grid_l((cam_l.width + block.x - 1) / block.x,
                    (cam_l.height + block.y - 1) / block.y);

        // Defined in surface_measurement.cu
        extern __global__
        void pyrDownFloat3Kernel(const float3* src, float3* dst,
                                 int srcWidth, int srcHeight,
                                 int dstWidth, int dstHeight);

        pyrDownFloat3Kernel<<<grid_l, block>>>(
            model.vertex_map[l - 1], model.vertex_map[l],
            cam_prev.width, cam_prev.height,
            cam_l.width, cam_l.height
        );
        CUDA_CHECK(cudaGetLastError());

        pyrDownFloat3Kernel<<<grid_l, block>>>(
            model.normal_map[l - 1], model.normal_map[l],
            cam_prev.width, cam_prev.height,
            cam_l.width, cam_l.height
        );
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace kf
