#pragma once

#include <iostream>
#include <vector>

#include "Eigen.h"

#define TRUNCATION 0.04f
#define MAX_WEIGHT 128.0f

struct Coord {
    int x;
    int y;
    int z;
};

// Forward declaration for GPU volume
struct short2;  // CUDA type

class TSDFVolume {
   public:
    TSDFVolume(float size, int resolution, Vector3f offset = Vector3f());
    TSDFVolume(int width, int height, int depth, float voxelSize,
               Vector3f offset = Vector3f());

    struct Voxel {
        float distance;
        float weight;
        Voxel()
            : distance(1.0f),
              weight(0.0f) {}  // Initialize: 1.0 = free space (normalized TSDF)
    };

    Voxel& getVoxel(int x, int y, int z);
    const Voxel& getVoxel(int x, int y, int z) const;
    float getVoxelDistanceValue(int x, int y, int z) const;

    // Trilinear interpolation of TSDF at a world-space position
    float getInterpolatedTSDF(const Eigen::Vector3f& worldPos) const;

    Vector3i getVoxelCoordinatesForWorldCoordinates(const Vector3f& pos) const;

    // Projective TSDF integration (CPU fallback)
    void integrate(const float* depthMap, int imageWidth, int imageHeight,
                   const Eigen::Matrix3f& intrinsics, const Eigen::Matrix4f& cameraPose);

    // Download GPU TSDF volume (short2) into CPU voxel array
    void downloadFromGpu(const void* d_tsdf_short2);

    void storeAsOff(const std::string& filenameBaseOut,
                    unsigned int frameNumber);

    static TSDFVolume buildSphere();

    int getWidth() const { return width; }

    int getHeight() const { return height; }

    int getDepth() const { return depth; }

    float getPhysicalSize() const { return size; }

    float getVoxelSize() const { return voxelSize; }

    Vector3f getOffset() const { return offset; }

    void printSdf(const Vector3i& from, const Vector3i& to,
                  std::ostream& out = std::cout);
    void countNonThreshold();

   private:
    std::vector<Voxel> voxels;
    int width, height, depth;
    const Vector3f offset;
    const float size;
    const float voxelSize;

    inline int toLinearIndex(int x, int y, int z) const {
        return x + width * (y + height * z);
    }

    inline Coord fromLinearIndex(int index) const {
        int x = index % width;
        int y = (index / width) % height;
        int z = index / (width * height);
        return Coord{.x = x, .y = y, .z = z};
    }

    float getVoxelWeightValue(int x, int y, int z) const;
};
