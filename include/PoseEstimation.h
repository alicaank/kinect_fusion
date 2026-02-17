#pragma once

#include <Eigen/Dense>
#include <iostream>
#include <cmath>

#include "KinectFusionConfig.cuh"

namespace kf {

// Forward declarations of CUDA functions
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
                  float* h_result);

// ============================================================================
// Convert Eigen::Matrix4f to GpuMat4
// ============================================================================
inline GpuMat4 toGpuMat4(const Eigen::Matrix4f& m) {
    GpuMat4 result;
    // Eigen defaults to column-major, same as our GpuMat4
    for (int i = 0; i < 16; i++) {
        result.data[i] = m.data()[i];
    }
    return result;
}

// ============================================================================
// Convert GpuMat4 to Eigen::Matrix4f
// ============================================================================
inline Eigen::Matrix4f toEigenMat4(const GpuMat4& m) {
    Eigen::Matrix4f result;
    for (int i = 0; i < 16; i++) {
        result.data()[i] = m.data[i];
    }
    return result;
}

// ============================================================================
// Coarse-to-fine ICP pose estimation (KinectFusion paper Section 3.5)
//
// Iterates from coarsest pyramid level to finest:
//   Level 2 (160×120): 4 iterations
//   Level 1 (320×240): 5 iterations
//   Level 0 (640×480): 10 iterations
//
// At each iteration:
//   1. CUDA kernel: projective data association + build 6×6 linear system
//   2. Host: solve 6×6 system with Eigen::FullPivLU
//   3. Update pose with left-increment
// ============================================================================
inline bool estimatePose(const GpuFrame& frame,
                         const GpuModel& model,
                         const CameraParameters& cam,
                         Eigen::Matrix4f& pose) {
    bool updated_pose = false;
    int max_correspondence_count = 0;

    // FIXED projection pose: the model was raycast from this pose (previous frame's)
    // Use this for projective data association so correspondences change as pose updates
    Eigen::Matrix4f raycast_pose_inv = pose.inverse();
    GpuMat4 gpu_raycast_pose_inv = toGpuMat4(raycast_pose_inv);

    // Iterate from coarsest to finest
    for (int level = NUM_LEVELS - 1; level >= 0; level--) {
        CameraParameters cam_l = cam.level(level);
        int iterations = ICP_ITERATIONS[level];

        for (int iter = 0; iter < iterations; iter++) {
            GpuMat4 gpu_pose = toGpuMat4(pose);

            // Run CUDA kernel to build the linear system
            float h_result[29];  // 21 (A^TA) + 6 (A^Tb) + 1 (count) + 1 (error)
            estimateStep(
                frame.vertex_map[level], frame.normal_map[level],
                model.vertex_map[level], model.normal_map[level],
                cam_l.width, cam_l.height,
                cam_l.width, cam_l.height,
                gpu_pose, gpu_raycast_pose_inv,
                cam_l,
                DISTANCE_THRESHOLD[level], ANGLE_THRESHOLD,
                h_result
            );

            int count = static_cast<int>(h_result[27]);
            float error = (count > 0) ? h_result[28] / count : 0.0f;
            max_correspondence_count = std::max(max_correspondence_count, count);

            if (count < 500) {
                std::cout << "  ICP level " << level << " iter " << iter
                          << ": too few correspondences (" << count << ")" << std::endl;
                continue;
            }

            // Reconstruct 6×6 matrix A^T A from upper triangle
            Eigen::Matrix<float, 6, 6> ATA;
            int k = 0;
            for (int i = 0; i < 6; i++) {
                for (int j = i; j < 6; j++) {
                    ATA(i, j) = h_result[k];
                    ATA(j, i) = h_result[k];  // symmetric
                    k++;
                }
            }

            // Reconstruct A^T b
            Eigen::Matrix<float, 6, 1> ATb;
            for (int i = 0; i < 6; i++) {
                ATb(i) = h_result[21 + i];
            }

            // Solve A^T A x = A^T b
            Eigen::Matrix<float, 6, 1> x = ATA.ldlt().solve(ATb);

            // Check for NaN
            if (!x.allFinite()) {
                std::cout << "  ICP level " << level << " iter " << iter
                          << ": NaN in solution, skipping" << std::endl;
                continue;
            }

            // Convert increment (rotation in SO3 + translation) to 4×4 matrix
            // x = [alpha_x, alpha_y, alpha_z, tx, ty, tz]
            float alpha_x = x(0), alpha_y = x(1), alpha_z = x(2);
            float tx = x(3), ty = x(4), tz = x(5);

            // Use Rodrigues formula for proper rotation (preserves orthogonality)
            Eigen::Matrix4f increment = Eigen::Matrix4f::Identity();
            Eigen::Vector3f omega(alpha_x, alpha_y, alpha_z);
            float theta = omega.norm();
            if (theta > 1e-10f) {
                Eigen::AngleAxisf aa(theta, omega / theta);
                increment.topLeftCorner<3, 3>() = aa.toRotationMatrix();
            }
            increment(0, 3) = tx;
            increment(1, 3) = ty;
            increment(2, 3) = tz;

            // Left-increment update
            pose = increment * pose;
            updated_pose = true;

            // Check convergence
            float update_norm = x.norm();
            if (update_norm < 1e-6f) {
                break;
            }
        }
    }

    if (!updated_pose) {
        std::cout << "  ICP failed: no valid update (max correspondences="
                  << max_correspondence_count << ")" << std::endl;
    }

    // Re-orthogonalize rotation matrix to prevent accumulated numerical drift
    // SVD: R = U * Σ * V^T → closest rotation = U * V^T
    Eigen::Matrix3f R = pose.topLeftCorner<3, 3>();
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
    pose.topLeftCorner<3, 3>() = svd.matrixU() * svd.matrixV().transpose();

    return updated_pose;
}

} // namespace kf
