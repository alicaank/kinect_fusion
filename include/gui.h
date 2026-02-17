#pragma once

// Pure C++ header — no CUDA includes.
// Must be includable from CUDA-compiled main.cpp.

#include <string>
#include <vector>
#include <cstdint>

#include <Eigen/Core>

namespace gui {

// ============================================================================
// OpenGL texture wrapper
// ============================================================================
struct Texture {
    unsigned int id = 0;
    int width = 0, height = 0;

    void create(int w, int h, bool is_float = false);
    void uploadRGBA(const uint8_t* data, int w, int h);
    void uploadDepth(const float* data, int w, int h, float min_d, float max_d);
    void uploadNormals(const float* normal_xyz, int w, int h);
    void destroy();
};

// ============================================================================
// Runtime-adjustable parameters (read by main loop)
// ============================================================================
struct GuiParams {
    float truncation = 0.04f;
    bool paused = false;
    bool step_once = false;
    bool request_export = false;
    bool request_reset = false;
    bool show_demo = false;
};

// ============================================================================
// Per-frame statistics (written by main loop)
// ============================================================================
struct FrameStats {
    int frame_idx = 0;
    int total_frames = 0;
    float fps = 0.0f;
    float time_measurement_ms = 0.0f;
    float time_icp_ms = 0.0f;
    float time_integration_ms = 0.0f;
    float time_raycast_ms = 0.0f;
    float time_total_ms = 0.0f;
    Eigen::Matrix4f current_pose = Eigen::Matrix4f::Identity();
};

// ============================================================================
// Initialization / main loop / shutdown
// ============================================================================
bool init(int width = 1600, int height = 900, const char* title = "KinectFusion");
bool shouldContinue();
void beginFrame();

// Rendering panels
void renderColorPanel(Texture& tex);
void renderDepthPanel(Texture& tex);
void renderRaycastPanel(Texture& tex);
void renderTrajectoryPanel(const std::vector<Eigen::Matrix4f>& poses,
                           int current_frame);
void renderControlsPanel(GuiParams& params, FrameStats& stats);
void render3DView(const float* vertices, const float* normals,
                  int num_points,
                  const std::vector<Eigen::Matrix4f>& poses,
                  int current_frame);

void endFrame();
void shutdown();

}  // namespace gui
