#include "TSDFVolume.h"

#include <chrono>
#include <cmath>
#include <stdexcept>

#include "MarchingCubes.h"
#include "Volume.h"

#include <cuda_runtime.h>

TSDFVolume::TSDFVolume(int width, int height, int depth, float voxelSize,
                       Vector3f offset)
    : width(width),
      height(height),
      depth(depth),
      size(voxelSize * width),
      voxelSize(voxelSize),
      offset(offset) {
    voxels.resize(width * height * depth);
    std::fill(voxels.begin(), voxels.end(), Voxel());
}

TSDFVolume::TSDFVolume(float size, int resolution, Vector3f offset)
    : TSDFVolume(resolution, resolution, resolution, size / resolution,
                 offset) {}

TSDFVolume TSDFVolume::buildSphere() {
    float radius = 4.f;
    float size = 10;
    int resolution = 256;
    TSDFVolume tsdf(size, resolution, Vector3f(0, 0, 0));

    float vsize = size / resolution;

    for (int x = 0; x < tsdf.width; x++) {
        for (int y = 0; y < tsdf.height; y++) {
            for (int z = 0; z < tsdf.depth; z++) {
                auto s = sqrt(pow((x - tsdf.width / 2.f) * vsize, 2) +
                              pow((y - tsdf.height / 2.f) * vsize, 2) +
                              pow((z - tsdf.depth / 2.f) * vsize, 2));
                auto d = s - radius;
                auto val = fmin(TRUNCATION, fmax(-TRUNCATION, d));
                tsdf.getVoxel(x, y, z).distance = val;
            }
        }
    }

    return tsdf;
}

void TSDFVolume::printSdf(const Vector3i& from, const Vector3i& to,
                          std::ostream& out) {
    std::cout << "[" << std::endl;
    for (int x = from.x(); x < to.x(); x++) {
        std::cout << "\t[" << std::endl;
        for (int y = from.y(); y < to.y(); y++) {
            std::cout << "\t\t[";
            for (int z = from.z(); z < to.z(); z++) {
                std::cout << getVoxel(x, y, z).distance;
                if (z < depth - 1) std::cout << ", ";
            }
            std::cout << "]";
            if (y < height - 1) std::cout << ",";
            std::cout << std::endl;
        }
        std::cout << "\t]";
        if (x < width - 1) std::cout << ",";
        std::cout << std::endl;
    }
    std::cout << "]" << std::endl;
}

void TSDFVolume::countNonThreshold() {
    size_t count = 0;
    for (int i = 0; i < width; i++) {
        for (int j = 0; j < height; j++) {
            for (int k = 0; k < depth; k++) {
                if (getVoxel(i, j, k).weight > 0.0f) {
                    count++;
                }
            }
        }
    }
    std::cout << count << " voxels with non-truncated value" << std::endl
              << "That's " << 100.f * count / (width * height * depth)
              << "% percent" << std::endl;
}

TSDFVolume::Voxel& TSDFVolume::getVoxel(int x, int y, int z) {
    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        throw std::out_of_range("Voxel coordinates are out of bounds");
    }
    return voxels[toLinearIndex(x, y, z)];
}

const TSDFVolume::Voxel& TSDFVolume::getVoxel(int x, int y, int z) const {
    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        throw std::out_of_range("Voxel coordinates are out of bounds");
    }
    return voxels[toLinearIndex(x, y, z)];
}

float TSDFVolume::getVoxelDistanceValue(int x, int y, int z) const {
    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        return 1.0f;  // Free space (normalized TSDF)
    }
    return voxels[toLinearIndex(x, y, z)].distance;
}

float TSDFVolume::getVoxelWeightValue(int x, int y, int z) const {
    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        return 0.0f;
    }
    return voxels[toLinearIndex(x, y, z)].weight;
}

Vector3i TSDFVolume::getVoxelCoordinatesForWorldCoordinates(
    const Vector3f& pos) const {
    return ((pos - offset) / voxelSize).cast<int>();
}

float TSDFVolume::getInterpolatedTSDF(const Eigen::Vector3f& worldPos) const {
    // Convert world position to continuous voxel coordinates
    Eigen::Vector3f voxelPos = (worldPos - offset) / voxelSize - Eigen::Vector3f(0.5f, 0.5f, 0.5f);

    int x0 = static_cast<int>(std::floor(voxelPos.x()));
    int y0 = static_cast<int>(std::floor(voxelPos.y()));
    int z0 = static_cast<int>(std::floor(voxelPos.z()));
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    int z1 = z0 + 1;

    // If any neighbor is out of bounds, fall back to nearest
    if (x0 < 0 || y0 < 0 || z0 < 0 || x1 >= width || y1 >= height || z1 >= depth) {
        int cx = std::max(0, std::min(width - 1, static_cast<int>(std::round(voxelPos.x()))));
        int cy = std::max(0, std::min(height - 1, static_cast<int>(std::round(voxelPos.y()))));
        int cz = std::max(0, std::min(depth - 1, static_cast<int>(std::round(voxelPos.z()))));
        return getVoxelDistanceValue(cx, cy, cz);
    }

    float fx = voxelPos.x() - x0;
    float fy = voxelPos.y() - y0;
    float fz = voxelPos.z() - z0;

    // Trilinear interpolation
    float c000 = getVoxelDistanceValue(x0, y0, z0);
    float c100 = getVoxelDistanceValue(x1, y0, z0);
    float c010 = getVoxelDistanceValue(x0, y1, z0);
    float c110 = getVoxelDistanceValue(x1, y1, z0);
    float c001 = getVoxelDistanceValue(x0, y0, z1);
    float c101 = getVoxelDistanceValue(x1, y0, z1);
    float c011 = getVoxelDistanceValue(x0, y1, z1);
    float c111 = getVoxelDistanceValue(x1, y1, z1);

    float c00 = c000 * (1 - fx) + c100 * fx;
    float c10 = c010 * (1 - fx) + c110 * fx;
    float c01 = c001 * (1 - fx) + c101 * fx;
    float c11 = c011 * (1 - fx) + c111 * fx;

    float c0 = c00 * (1 - fy) + c10 * fy;
    float c1 = c01 * (1 - fy) + c11 * fy;

    return c0 * (1 - fz) + c1 * fz;
}

void TSDFVolume::integrate(const float* depthMap, int imageWidth, int imageHeight,
                           const Eigen::Matrix3f& intrinsics, const Eigen::Matrix4f& cameraPose) {
    auto start = std::chrono::high_resolution_clock::now();

    // Camera pose is camera-to-world. We need world-to-camera.
    const Eigen::Matrix4f worldToCamera = cameraPose.inverse();
    const Eigen::Matrix3f rotation_wc = worldToCamera.block<3, 3>(0, 0);
    const Eigen::Vector3f translation_wc = worldToCamera.block<3, 1>(0, 3);

    const float fx = intrinsics(0, 0);
    const float fy = intrinsics(1, 1);
    const float cx = intrinsics(0, 2);
    const float cy = intrinsics(1, 2);

    std::cout << "Projective TSDF integration (" << width << "x" << height << "x" << depth << ")..." << std::endl;

#pragma omp parallel for schedule(dynamic) collapse(2)
    for (int vz = 0; vz < depth; vz++) {
        for (int vy = 0; vy < height; vy++) {
            for (int vx = 0; vx < width; vx++) {
                // Voxel center in world coordinates
                Eigen::Vector3f voxelWorld =
                    offset + Eigen::Vector3f(vx + 0.5f, vy + 0.5f, vz + 0.5f) * voxelSize;

                // Transform voxel to camera coordinates
                Eigen::Vector3f voxelCam = rotation_wc * voxelWorld + translation_wc;

                // Voxel must be in front of the camera
                if (voxelCam.z() <= 0.0f) continue;

                // Project voxel into image plane
                float u = fx * (voxelCam.x() / voxelCam.z()) + cx;
                float v = fy * (voxelCam.y() / voxelCam.z()) + cy;

                int ui = static_cast<int>(std::round(u));
                int vi = static_cast<int>(std::round(v));

                if (ui < 0 || ui >= imageWidth || vi < 0 || vi >= imageHeight)
                    continue;

                float measuredDepth = depthMap[vi * imageWidth + ui];
                if (measuredDepth <= 0.0f || !std::isfinite(measuredDepth))
                    continue;

                // Projective SDF (KinectFusion paper / KinectFusionLib reference)
                // lambda accounts for the ray direction at this pixel
                float lambda_x = (ui - cx) / fx;
                float lambda_y = (vi - cy) / fy;
                float lambda = std::sqrt(lambda_x * lambda_x + lambda_y * lambda_y + 1.0f);
                float sdf = (-1.0f) * ((1.0f / lambda) * voxelCam.norm() - measuredDepth);

                // Skip voxels too far behind the surface
                if (sdf < -TRUNCATION) continue;

                float tsdf = std::min(1.0f, sdf / TRUNCATION);

                // Weight: closer measurements are more reliable (1/depth^2)
                // Clamped to [0.1, 1.0] to avoid extreme values
                float weight = std::min(1.0f, std::max(0.1f, 1.0f / (measuredDepth * measuredDepth)));

                Voxel& voxel = voxels[toLinearIndex(vx, vy, vz)];
                voxel.distance = (voxel.distance * voxel.weight + tsdf * weight) /
                                 (voxel.weight + weight);
                voxel.weight = std::min(voxel.weight + weight, MAX_WEIGHT);
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Integration took " << elapsed.count() << " seconds." << std::endl;
}

void TSDFVolume::downloadFromGpu(const void* d_tsdf_short2) {
    size_t total = (size_t)width * height * depth;
    std::vector<short2> gpu_data(total);
    cudaMemcpy(gpu_data.data(), d_tsdf_short2, total * sizeof(short2),
               cudaMemcpyDeviceToHost);

    // Convert short2 to Voxel format
    #pragma omp parallel for
    for (size_t i = 0; i < total; i++) {
        voxels[i].distance = static_cast<float>(gpu_data[i].x) / 32767.0f;
        voxels[i].weight = static_cast<float>(gpu_data[i].y);
    }
}

void TSDFVolume::storeAsOff(const std::string& filenameBaseOut,
                            unsigned int frameNumber) {
    std::stringstream ss;
    ss << filenameBaseOut << "tsdf_volume_" << frameNumber << ".off";
    std::cout << "Storing TSDFVolume as OFF at: " << ss.str() << "..."
              << std::endl;

    // convert our TSDF to Volume
    Vector3d volMin(offset.x(), offset.y(), offset.z());
    Vector3d volMax(offset.x() + width * voxelSize,
                    offset.y() + height * voxelSize,
                    offset.z() + depth * voxelSize);
    Volume vol(volMin, volMax, width, height, depth, 1);

#pragma omp parallel for collapse(3)
    for (unsigned int x = 0; x < vol.getDimX(); x++) {
        for (unsigned int y = 0; y < vol.getDimY(); y++) {
            for (unsigned int z = 0; z < vol.getDimZ(); z++) {
                Voxel vox = getVoxel(x, y, z);
                vol.set(x, y, z, vox.distance);
            }
        }
    }

    // extract the zero iso-surface using marching cubes

    std::vector<SimpleMesh> meshes(
        omp_get_max_threads());  // Vector of meshes, one per thread

    // Count duration of marching cubes
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel for collapse(2) schedule(dynamic)
    for (unsigned int x = 0; x < vol.getDimX() - 1; x++) {
        for (unsigned int y = 0; y < vol.getDimY() - 1; y++) {
            for (unsigned int z = 0; z < vol.getDimZ() - 1; z++) {
                // Skip cells where any corner is unobserved (weight == 0)
                // This prevents ghost surfaces at truncation band boundaries
                bool allObserved = true;
                for (int dx = 0; dx <= 1 && allObserved; dx++) {
                    for (int dy = 0; dy <= 1 && allObserved; dy++) {
                        for (int dz = 0; dz <= 1 && allObserved; dz++) {
                            if (getVoxelWeightValue(x + dx, y + dy, z + dz) <= 0.0f)
                                allObserved = false;
                        }
                    }
                }
                if (!allObserved) continue;

                int thread_id =
                    omp_get_thread_num();  // Get the current thread's ID
                ProcessVolumeCell(&vol, x, y, z, 0.00f,
                                  &meshes[thread_id]);  // Use thread-local mesh
            }
        }
    }
    printf("\n");

    // Combine all the meshes into one
    SimpleMesh finalMesh;
    for (const auto& mesh : meshes) {
        finalMesh =
            SimpleMesh::joinMeshes(finalMesh, mesh, Matrix4f::Identity());
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Marching Cubes took " << elapsed.count() << " seconds."
              << std::endl;
    std::cout << "Processed " << vol.getDimX() << " x-slices in total."
              << std::endl;
    auto it_per_sec = vol.getDimX() / elapsed.count();
    std::cout << "That's " << it_per_sec << " it/s" << std::endl;

    // write mesh to file
    if (!finalMesh.writeMesh(ss.str())) {
        std::cout << "ERROR: unable to write output file!" << std::endl;
    }
}
