#include <iostream>
#include <fstream>
#include <iomanip>
#include <random>
#include <chrono>

#include "Eigen.h"
#include "KinectFusionConfig.cuh"
#include "PoseEstimation.h"
#include "SimpleMesh.h"
#include "TSDFVolume.h"
#include "VirtualSensor.h"
#include "cxxopts.hpp"
#include "gui.h"

// Forward declarations of CUDA host wrappers (defined in .cu files)
namespace kf {
    void surfaceMeasurement(GpuFrame& frame, const float* d_raw_depth,
                            const CameraParameters& cam);
    void integrateVolume(GpuVolume& volume,
                         const float* d_depth_map,
                         int image_width, int image_height,
                         const GpuMat4& camera_to_world,
                         float fx, float fy, float cx, float cy,
                         float truncation_dist);
    void raycastTSDF(GpuModel& model,
                     const GpuVolume& volume,
                     const GpuMat4& camera_to_world,
                     const CameraParameters& cam,
                     float truncation_dist);
}

int run(const std::string& datasetPath, const std::string& filenameBaseOut,
        float size, int resolution, Vector3f offset,
        unsigned int stopAfterFrame, bool enableGui) {
    // ========================================================================
    // Initialize sensor
    // ========================================================================
    std::cout << "Initialize virtual sensor..." << std::endl;
    VirtualSensor sensor;
    if (!sensor.init(datasetPath)) {
        std::cout << "Failed to initialize the sensor!\nCheck file path!" << std::endl;
        return -1;
    }

    // Load first frame
    sensor.processNextFrame();

    int imageWidth = sensor.getDepthImageWidth();
    int imageHeight = sensor.getDepthImageHeight();
    Matrix3f intrinsics = sensor.getDepthIntrinsics();

    float fx = intrinsics(0, 0);
    float fy = intrinsics(1, 1);
    float cx = intrinsics(0, 2);
    float cy = intrinsics(1, 2);

    std::cout << "Image size: " << imageWidth << "x" << imageHeight << std::endl;
    std::cout << "Intrinsics: fx=" << fx << " fy=" << fy
              << " cx=" << cx << " cy=" << cy << std::endl;

    // ========================================================================
    // Initialize GUI (if enabled)
    // ========================================================================
    gui::Texture texColor, texDepth, texRaycast;
    gui::GuiParams guiParams;
    gui::FrameStats guiStats;
    guiStats.total_frames = stopAfterFrame;
    guiParams.truncation = TRUNCATION;

    if (enableGui) {
        if (!gui::init(1600, 900, "KinectFusion CUDA")) {
            std::cerr << "Failed to initialize GUI, falling back to headless mode\n";
            enableGui = false;
        } else {
            texColor.create(imageWidth, imageHeight);
            texDepth.create(imageWidth, imageHeight);
            texRaycast.create(imageWidth, imageHeight);
        }
    }

    // CPU buffers for visualization (download from GPU each frame)
    std::vector<float> h_model_vertices;
    std::vector<float> h_model_normals;
    if (enableGui) {
        h_model_vertices.resize(imageWidth * imageHeight * 3);
        h_model_normals.resize(imageWidth * imageHeight * 3);
    }

    // ========================================================================
    // Set up GPU data structures
    // ========================================================================
    kf::CameraParameters cam(fx, fy, cx, cy, imageWidth, imageHeight);

    kf::GpuFrame frame;
    frame.allocate(cam);

    kf::GpuModel model;
    model.allocate(cam);

    kf::GpuVolume gpu_volume;
    gpu_volume.allocate(resolution, resolution, resolution,
                        size / resolution,
                        offset.x(), offset.y(), offset.z());

    TSDFVolume tsdfVolume(size, resolution, offset);

    float* d_raw_depth;
    CUDA_CHECK(cudaMalloc(&d_raw_depth, imageWidth * imageHeight * sizeof(float)));

    Eigen::Matrix4f currentCameraToWorld = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f lastGoodPose = currentCameraToWorld;  // for tracking recovery
    std::vector<Eigen::Matrix4f> estimatedPoses;  // camera-to-world poses
    std::vector<double> poseTimestamps;  // for trajectory output
    estimatedPoses.push_back(currentCameraToWorld);
    poseTimestamps.push_back(sensor.getCurrentTimestamp());

    float truncation = guiParams.truncation;

    // CUDA events for non-blocking timing
    cudaEvent_t ev_start, ev_meas, ev_icp, ev_integ, ev_ray;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_meas);
    cudaEventCreate(&ev_icp);
    cudaEventCreate(&ev_integ);
    cudaEventCreate(&ev_ray);

    // ========================================================================
    // Process first frame
    // ========================================================================
    std::cout << "\n=== Frame 0 ===" << std::endl;

    CUDA_CHECK(cudaMemcpy(d_raw_depth, sensor.getDepth(),
                          imageWidth * imageHeight * sizeof(float),
                          cudaMemcpyHostToDevice));

    kf::surfaceMeasurement(frame, d_raw_depth, cam);

    kf::GpuMat4 gpu_pose = kf::toGpuMat4(currentCameraToWorld);
    kf::integrateVolume(gpu_volume, d_raw_depth,
                        imageWidth, imageHeight,
                        gpu_pose, fx, fy, cx, cy, truncation);

    kf::raycastTSDF(model, gpu_volume, gpu_pose, cam, truncation);

    // ========================================================================
    // Main loop
    // ========================================================================
    int frameIdx = 1;
    bool processing_done = false;
    int icp_fail_streak = 0;

    auto shouldLoop = [&]() -> bool {
        if (enableGui) return gui::shouldContinue();
        return !processing_done;
    };

    while (shouldLoop()) {
        auto t_frame_start = std::chrono::high_resolution_clock::now();

        if (enableGui) gui::beginFrame();

        // Check if we should process a new frame
        bool should_process = !processing_done && !guiParams.paused;
        if (guiParams.step_once) {
            should_process = true;
            guiParams.step_once = false;
        }

        truncation = guiParams.truncation;

        if (should_process) {
            bool stop_reached = !(sensor.processNextFrame() &&
                                  frameIdx < (int)stopAfterFrame);

            // Export mesh only at the very end (no periodic stalls)
            if (stop_reached) {
                tsdfVolume.downloadFromGpu(gpu_volume.tsdf);
                tsdfVolume.storeAsOff(filenameBaseOut, frameIdx);

                // Save estimated trajectory in TUM format for ATE evaluation
                std::string trajFile = filenameBaseOut + "estimated_trajectory.txt";
                std::ofstream ofs(trajFile);
                ofs << std::fixed << std::setprecision(6);
                for (size_t i = 0; i < estimatedPoses.size(); i++) {
                    const auto& T = estimatedPoses[i];
                    Eigen::Matrix3f R = T.block<3,3>(0,0);
                    Eigen::Quaternionf q(R);
                    ofs << poseTimestamps[i] << " "
                        << T(0,3) << " " << T(1,3) << " " << T(2,3) << " "
                        << q.x() << " " << q.y() << " " << q.z() << " " << q.w()
                        << "\n";
                }
                ofs.close();
                std::cout << "Saved trajectory to " << trajFile << " (" << estimatedPoses.size() << " poses)" << std::endl;
            }
            if (stop_reached) {
                processing_done = true;
                if (!enableGui) break;
            } else {
                std::cout << "\n=== Frame " << frameIdx << " ===" << std::endl;

                // Upload raw depth
                CUDA_CHECK(cudaMemcpy(d_raw_depth, sensor.getDepth(),
                                      imageWidth * imageHeight * sizeof(float),
                                      cudaMemcpyHostToDevice));

                // Use CUDA events for timing (non-blocking, no pipeline stalls)
                cudaEventRecord(ev_start);

                // Step 1: Surface measurement
                kf::surfaceMeasurement(frame, d_raw_depth, cam);
                cudaEventRecord(ev_meas);

                // Step 2: ICP pose estimation
                bool tracking_ok = kf::estimatePose(frame, model, cam, currentCameraToWorld);
                if (!tracking_ok) {
                    icp_fail_streak++;
                    std::cout << "  Tracking lost at frame " << frameIdx
                              << " (streak=" << icp_fail_streak
                              << "). Skip TSDF integration." << std::endl;

                    // Recovery: after 5 consecutive failures, revert to last good pose
                    // and re-raycast the model from there
                    if (icp_fail_streak >= 5) {
                        std::cout << "  Attempting recovery: reverting to last good pose" << std::endl;
                        currentCameraToWorld = lastGoodPose;
                        kf::GpuMat4 recovery_pose = kf::toGpuMat4(lastGoodPose);
                        kf::raycastTSDF(model, gpu_volume, recovery_pose, cam, truncation);
                        icp_fail_streak = 0;
                    }
                } else {
                    icp_fail_streak = 0;
                    lastGoodPose = currentCameraToWorld;
                }
                cudaEventRecord(ev_icp);

                Eigen::Matrix4f currentCameraPose = currentCameraToWorld.inverse();
                estimatedPoses.push_back(currentCameraToWorld);  // store camera-to-world for visualization
                poseTimestamps.push_back(sensor.getCurrentTimestamp());

                if (frameIdx % 50 == 0 || frameIdx == 1 || frameIdx == 10) {
                    Eigen::Vector3f t = currentCameraToWorld.block<3,1>(0,3);
                    std::cout << "  Pose T: (" << t.x() << ", " << t.y() << ", " << t.z() << ")" << std::endl;
                }

                // Step 3: TSDF integration
                gpu_pose = kf::toGpuMat4(currentCameraToWorld);
                if (tracking_ok) {
                    kf::integrateVolume(gpu_volume, d_raw_depth,
                                        imageWidth, imageHeight,
                                        gpu_pose, fx, fy, cx, cy, truncation);
                }
                cudaEventRecord(ev_integ);

                // Step 4: Raycast
                kf::raycastTSDF(model, gpu_volume, gpu_pose, cam, truncation);
                cudaEventRecord(ev_ray);

                // Sync only once at the end to read back event timings
                cudaEventSynchronize(ev_ray);
                float t_meas, t_icp, t_integ, t_ray;
                cudaEventElapsedTime(&t_meas, ev_start, ev_meas);
                cudaEventElapsedTime(&t_icp, ev_meas, ev_icp);
                cudaEventElapsedTime(&t_integ, ev_icp, ev_integ);
                cudaEventElapsedTime(&t_ray, ev_integ, ev_ray);
                guiStats.time_measurement_ms = t_meas;
                guiStats.time_icp_ms = t_icp;
                guiStats.time_integration_ms = t_integ;
                guiStats.time_raycast_ms = t_ray;
                guiStats.current_pose = currentCameraToWorld;  // display camera-to-world

                frameIdx++;
            }
        }

        // Handle export request from GUI
        if (guiParams.request_export) {
            guiParams.request_export = false;
            tsdfVolume.downloadFromGpu(gpu_volume.tsdf);
            tsdfVolume.storeAsOff(filenameBaseOut, frameIdx);
            std::cout << "Exported mesh at frame " << frameIdx << std::endl;
        }

        guiStats.frame_idx = frameIdx;

        // Update GUI textures
        if (enableGui) {
            // Color image
            texColor.uploadRGBA(sensor.getColorRGBX(), imageWidth, imageHeight);

            // Depth map
            texDepth.uploadDepth(sensor.getDepth(), imageWidth, imageHeight,
                                 0.3f, 5.0f);

            // Download raycast model only when new data was produced
            int nPixels = imageWidth * imageHeight;
            if (should_process && !processing_done) {
                CUDA_CHECK(cudaMemcpy(h_model_vertices.data(), model.vertex_map[0],
                                      nPixels * sizeof(float3), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_model_normals.data(), model.normal_map[0],
                                      nPixels * sizeof(float3), cudaMemcpyDeviceToHost));

                // Upload normals as raycast visualization
                texRaycast.uploadNormals(h_model_normals.data(), imageWidth, imageHeight);
            }

            // Timing
            auto t_frame_end = std::chrono::high_resolution_clock::now();
            guiStats.time_total_ms =
                std::chrono::duration<float, std::milli>(t_frame_end - t_frame_start).count();
            guiStats.fps = guiStats.time_total_ms > 0 ?
                1000.0f / guiStats.time_total_ms : 0.0f;

            // Render panels
            gui::renderColorPanel(texColor);
            gui::renderDepthPanel(texDepth);
            gui::renderRaycastPanel(texRaycast);
            gui::render3DView(h_model_vertices.data(), h_model_normals.data(),
                              nPixels, estimatedPoses, (int)estimatedPoses.size() - 1);
            gui::renderTrajectoryPanel(estimatedPoses, (int)estimatedPoses.size() - 1);
            gui::renderControlsPanel(guiParams, guiStats);

            gui::endFrame();

            // Keyboard shortcuts (check after endFrame to avoid double events)
            // Space = pause, N = step, E = export
        }
    }

    // ========================================================================
    // Cleanup
    // ========================================================================
    if (enableGui) {
        texColor.destroy();
        texDepth.destroy();
        texRaycast.destroy();
        gui::shutdown();
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_meas);
    cudaEventDestroy(ev_icp);
    cudaEventDestroy(ev_integ);
    cudaEventDestroy(ev_ray);
    cudaFree(d_raw_depth);
    frame.free();
    model.free();
    gpu_volume.free();

    std::cout << "\nDone! Processed " << frameIdx << " frames." << std::endl;
    return 0;
}

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options(argv[0], " - KinectFusion CUDA");
        options.allow_unrecognised_options().add_options()(
            "d,dataset", "Path to the dataset", cxxopts::value<std::string>())(
            "o,output", "Base output filename", cxxopts::value<std::string>())(
            "r,resolution", "TSDF resolution", cxxopts::value<int>())(
            "s,stopAfterFrame", "Stop after this number of frames",
            cxxopts::value<unsigned int>())(
            "x,dx", "X-offset", cxxopts::value<float>())(
            "y,dy", "Y-offset", cxxopts::value<float>())(
            "z,dz", "Z-offset", cxxopts::value<float>())(
            "nogui", "Run without GUI (headless batch mode)")(
            "h,help", "Print help");

        auto result = options.parse(argc, argv);

        if (result.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }

        std::string datasetPath = "../Data/rgbd_dataset_freiburg1_xyz/";
        if (result.count("dataset")) {
            datasetPath = result["dataset"].as<std::string>();
        }

        std::string filenameBaseOut = "mesh_";
        if (result.count("output")) {
            filenameBaseOut = result["output"].as<std::string>();
        }

        float size = 3.0f;
        if (result.count("size")) {
            size = result["size"].as<float>();
        }

        int resolution = 512;
        if (result.count("resolution")) {
            resolution = result["resolution"].as<int>();
        }

        unsigned int stopAfterFrame = 798;
        if (result.count("stopAfterFrame")) {
            stopAfterFrame = result["stopAfterFrame"].as<unsigned int>();
        }

        float dx = -1.5f;
        if (result.count("dx")) {
            dx = result["dx"].as<float>();
        }

        float dy = -1.5f;
        if (result.count("dy")) {
            dy = result["dy"].as<float>();
        }

        float dz = 0.5f;
        if (result.count("dz")) {
            dz = result["dz"].as<float>();
        }

        bool enableGui = !result.count("nogui");

        std::cout << "=== KinectFusion CUDA ===" << std::endl;
        std::cout << "Dataset: " << datasetPath << std::endl;
        std::cout << "Output: " << filenameBaseOut << std::endl;
        std::cout << "Volume: " << size << "m, " << resolution << "^3 voxels" << std::endl;
        std::cout << "Offset: (" << dx << ", " << dy << ", " << dz << ")" << std::endl;
        std::cout << "Frames: " << stopAfterFrame << std::endl;
        std::cout << "GUI: " << (enableGui ? "enabled" : "disabled") << std::endl;

        return run(datasetPath, filenameBaseOut, size, resolution,
                   Vector3f(dx, dy, dz), stopAfterFrame, enableGui);
    } catch (cxxopts::exceptions::option_has_no_value& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
