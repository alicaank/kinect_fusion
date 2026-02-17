// gui.cpp — Dear ImGui + GLFW + OpenGL 3.3 real-time dashboard for KinectFusion
// Compiled as plain C++ (NOT CUDA).

#include "gui.h"

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace gui {

// ============================================================================
// Globals
// ============================================================================
static GLFWwindow* g_window = nullptr;

// FPS tracking
static float g_fps_history[120] = {};
static int   g_fps_offset = 0;

// 3D orbit camera state
static float g_orbit_yaw   = -30.0f;
static float g_orbit_pitch =  25.0f;
static float g_orbit_dist  =  5.0f;
static float g_orbit_cx    =  0.0f;
static float g_orbit_cy    =  0.0f;
static float g_orbit_cz    = -2.0f;
static bool  g_orbit_dragging = false;
static bool  g_orbit_panning  = false;
static double g_orbit_last_x = 0, g_orbit_last_y = 0;
static bool  g_first_frame = true;

// 3D rendering resources
static GLuint g_pointcloud_vao = 0, g_pointcloud_vbo = 0;
static GLuint g_line_vao = 0, g_line_vbo = 0;
static GLuint g_shader_pc = 0, g_shader_line = 0;
static int    g_num_pc_points = 0;

// Turbo-like colormap LUT (256 entries)
static uint8_t g_turbo_lut[256][3];

static void buildTurboLUT() {
    // Simplified turbo-like colormap
    for (int i = 0; i < 256; i++) {
        float t = i / 255.0f;
        float r, g, b;
        if (t < 0.25f) {
            float s = t / 0.25f;
            r = 0.18f + 0.50f * s;
            g = 0.0f  + 0.30f * s;
            b = 0.53f + 0.47f * s;
        } else if (t < 0.5f) {
            float s = (t - 0.25f) / 0.25f;
            r = 0.68f + 0.32f * s;
            g = 0.30f + 0.45f * s;
            b = 1.0f  - 0.80f * s;
        } else if (t < 0.75f) {
            float s = (t - 0.5f) / 0.25f;
            r = 1.0f;
            g = 0.75f + 0.15f * s;
            b = 0.20f - 0.15f * s;
        } else {
            float s = (t - 0.75f) / 0.25f;
            r = 1.0f  - 0.20f * s;
            g = 0.90f - 0.60f * s;
            b = 0.05f;
        }
        g_turbo_lut[i][0] = (uint8_t)(r * 255);
        g_turbo_lut[i][1] = (uint8_t)(g * 255);
        g_turbo_lut[i][2] = (uint8_t)(b * 255);
    }
}

// ============================================================================
// Shader helpers
// ============================================================================
static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    int ok; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512]; glGetShaderInfoLog(s, 512, nullptr, log);
        fprintf(stderr, "Shader compile error: %s\n", log);
    }
    return s;
}

static GLuint linkProgram(GLuint vs, GLuint fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    int ok; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512]; glGetProgramInfoLog(p, 512, nullptr, log);
        fprintf(stderr, "Program link error: %s\n", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

// Point cloud shader (position + normal → lit shading)
static const char* pc_vs = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
uniform mat4 uMVP;
uniform mat3 uNormalMat;
out vec3 vNormal;
out vec3 vPos;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = 2.0;
    vNormal = normalize(uNormalMat * aNormal);
    vPos = aPos;
}
)";

static const char* pc_fs = R"(
#version 330 core
in vec3 vNormal;
in vec3 vPos;
out vec4 FragColor;
void main() {
    vec3 lightDir = normalize(vec3(0.3, 0.8, 0.5));
    float diff = max(dot(vNormal, lightDir), 0.0);
    float amb = 0.25;
    vec3 color = vec3(0.7, 0.75, 0.8) * (amb + 0.75 * diff);
    FragColor = vec4(color, 1.0);
}
)";

// Line shader (position + color)
static const char* line_vs = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uMVP;
out vec3 vColor;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    vColor = aColor;
}
)";

static const char* line_fs = R"(
#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, 1.0);
}
)";

static void initShaders() {
    g_shader_pc = linkProgram(compileShader(GL_VERTEX_SHADER, pc_vs),
                              compileShader(GL_FRAGMENT_SHADER, pc_fs));
    g_shader_line = linkProgram(compileShader(GL_VERTEX_SHADER, line_vs),
                                compileShader(GL_FRAGMENT_SHADER, line_fs));

    glGenVertexArrays(1, &g_pointcloud_vao);
    glGenBuffers(1, &g_pointcloud_vbo);

    glGenVertexArrays(1, &g_line_vao);
    glGenBuffers(1, &g_line_vbo);
}

// ============================================================================
// Texture implementation
// ============================================================================
void Texture::create(int w, int h, bool is_float) {
    width = w; height = h;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    if (is_float)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    else
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Texture::uploadRGBA(const uint8_t* data, int w, int h) {
    if (!id || !data) return;
    width = w; height = h;
    glBindTexture(GL_TEXTURE_2D, id);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Texture::uploadDepth(const float* data, int w, int h, float min_d, float max_d) {
    if (!id || !data) return;
    width = w; height = h;
    std::vector<uint8_t> rgba(w * h * 4);
    float range = max_d - min_d;
    if (range < 1e-6f) range = 1.0f;
    for (int i = 0; i < w * h; i++) {
        float d = data[i];
        if (d <= 0.0f || d > 10.0f || std::isnan(d) || std::isinf(d)) {
            rgba[i*4+0] = 0; rgba[i*4+1] = 0; rgba[i*4+2] = 0; rgba[i*4+3] = 255;
        } else {
            float t = std::min(1.0f, std::max(0.0f, (d - min_d) / range));
            int idx = (int)(t * 255);
            idx = std::min(255, std::max(0, idx));
            rgba[i*4+0] = g_turbo_lut[idx][0];
            rgba[i*4+1] = g_turbo_lut[idx][1];
            rgba[i*4+2] = g_turbo_lut[idx][2];
            rgba[i*4+3] = 255;
        }
    }
    glBindTexture(GL_TEXTURE_2D, id);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Texture::uploadNormals(const float* normal_xyz, int w, int h) {
    if (!id || !normal_xyz) return;
    width = w; height = h;
    std::vector<uint8_t> rgba(w * h * 4);
    for (int i = 0; i < w * h; i++) {
        float nx = normal_xyz[i*3+0];
        float ny = normal_xyz[i*3+1];
        float nz = normal_xyz[i*3+2];
        if (std::isnan(nx) || std::isnan(ny) || std::isnan(nz)) {
            rgba[i*4+0] = 30; rgba[i*4+1] = 30; rgba[i*4+2] = 40; rgba[i*4+3] = 255;
        } else {
            rgba[i*4+0] = (uint8_t)((nx * 0.5f + 0.5f) * 255);
            rgba[i*4+1] = (uint8_t)((ny * 0.5f + 0.5f) * 255);
            rgba[i*4+2] = (uint8_t)((-nz * 0.5f + 0.5f) * 255);
            rgba[i*4+3] = 255;
        }
    }
    glBindTexture(GL_TEXTURE_2D, id);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Texture::destroy() {
    if (id) { glDeleteTextures(1, &id); id = 0; }
}

// ============================================================================
// Image panel helper — aspect-ratio preserving display
// ============================================================================
static void imagePanel(const char* label, const Texture& tex) {
    ImGui::Begin(label);
    if (tex.id && tex.width > 0 && tex.height > 0) {
        ImVec2 avail = ImGui::GetContentRegionAvail();
        float aspect = (float)tex.width / tex.height;
        float dw = avail.x;
        float dh = avail.x / aspect;
        if (dh > avail.y) { dh = avail.y; dw = avail.y * aspect; }
        // Center
        float pad_x = (avail.x - dw) * 0.5f;
        float pad_y = (avail.y - dh) * 0.5f;
        if (pad_x > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad_x);
        if (pad_y > 0) ImGui::SetCursorPosY(ImGui::GetCursorPosY() + pad_y);
        ImGui::Image((ImTextureID)(intptr_t)tex.id, ImVec2(dw, dh));
    } else {
        ImGui::TextDisabled("No data");
    }
    ImGui::End();
}

// ============================================================================
// Orbit camera helpers
// ============================================================================
struct Mat4 {
    float m[16] = {};
    static Mat4 identity() {
        Mat4 r; memset(r.m, 0, 64);
        r.m[0]=r.m[5]=r.m[10]=r.m[15]=1; return r;
    }
    static Mat4 perspective(float fov, float aspect, float znear, float zfar) {
        Mat4 r; memset(r.m, 0, 64);
        float f = 1.0f / tanf(fov * 0.5f);
        r.m[0] = f / aspect; r.m[5] = f;
        r.m[10] = (zfar + znear) / (znear - zfar);
        r.m[11] = -1.0f;
        r.m[14] = 2.0f * zfar * znear / (znear - zfar);
        return r;
    }
    static Mat4 lookAt(float ex, float ey, float ez,
                       float cx, float cy, float cz,
                       float ux, float uy, float uz) {
        float fx = cx-ex, fy = cy-ey, fz = cz-ez;
        float fl = sqrtf(fx*fx+fy*fy+fz*fz);
        fx/=fl; fy/=fl; fz/=fl;
        float sx = fy*uz-fz*uy, sy = fz*ux-fx*uz, sz = fx*uy-fy*ux;
        float sl = sqrtf(sx*sx+sy*sy+sz*sz);
        sx/=sl; sy/=sl; sz/=sl;
        float uux = sy*fz-sz*fy, uuy = sz*fx-sx*fz, uuz = sx*fy-sy*fx;
        Mat4 r;
        r.m[0]=sx;  r.m[4]=sy;  r.m[8]=sz;   r.m[12]=-(sx*ex+sy*ey+sz*ez);
        r.m[1]=uux; r.m[5]=uuy; r.m[9]=uuz;  r.m[13]=-(uux*ex+uuy*ey+uuz*ez);
        r.m[2]=-fx; r.m[6]=-fy; r.m[10]=-fz; r.m[14]=(fx*ex+fy*ey+fz*ez);
        r.m[3]=0;   r.m[7]=0;   r.m[11]=0;   r.m[15]=1;
        return r;
    }
    Mat4 operator*(const Mat4& b) const {
        Mat4 r; memset(r.m, 0, 64);
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) for(int k=0;k<4;k++)
            r.m[j*4+i] += m[k*4+i] * b.m[j*4+k];
        return r;
    }
};

static void extractNormalMat(const Mat4& view, float out[9]) {
    out[0]=view.m[0]; out[1]=view.m[1]; out[2]=view.m[2];
    out[3]=view.m[4]; out[4]=view.m[5]; out[5]=view.m[6];
    out[6]=view.m[8]; out[7]=view.m[9]; out[8]=view.m[10];
}

// ============================================================================
// Init / loop / shutdown
// ============================================================================
bool init(int width, int height, const char* title) {
    if (!glfwInit()) {
        fprintf(stderr, "Failed to init GLFW\n");
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    g_window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!g_window) {
        fprintf(stderr, "Failed to create GLFW window\n");
        glfwTerminate();
        return false;
    }
    glfwMakeContextCurrent(g_window);
    glfwSwapInterval(1);  // VSync

    if (glewInit() != GLEW_OK) {
        fprintf(stderr, "Failed to init GLEW\n");
        return false;
    }

    // ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigDockingWithShift = false;

    // Dark theme with blue accents
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.WindowBorderSize = 1.0f;
    style.FramePadding = ImVec2(6, 4);
    style.ItemSpacing = ImVec2(8, 5);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg]            = ImVec4(0.10f, 0.10f, 0.13f, 1.00f);
    c[ImGuiCol_TitleBg]             = ImVec4(0.08f, 0.08f, 0.11f, 1.00f);
    c[ImGuiCol_TitleBgActive]       = ImVec4(0.14f, 0.18f, 0.28f, 1.00f);
    c[ImGuiCol_Header]              = ImVec4(0.18f, 0.22f, 0.35f, 0.80f);
    c[ImGuiCol_HeaderHovered]       = ImVec4(0.26f, 0.36f, 0.58f, 0.80f);
    c[ImGuiCol_HeaderActive]        = ImVec4(0.26f, 0.36f, 0.58f, 1.00f);
    c[ImGuiCol_Button]              = ImVec4(0.20f, 0.28f, 0.45f, 1.00f);
    c[ImGuiCol_ButtonHovered]       = ImVec4(0.28f, 0.38f, 0.58f, 1.00f);
    c[ImGuiCol_ButtonActive]        = ImVec4(0.32f, 0.44f, 0.68f, 1.00f);
    c[ImGuiCol_FrameBg]             = ImVec4(0.14f, 0.14f, 0.18f, 1.00f);
    c[ImGuiCol_FrameBgHovered]      = ImVec4(0.20f, 0.24f, 0.35f, 1.00f);
    c[ImGuiCol_FrameBgActive]       = ImVec4(0.24f, 0.30f, 0.42f, 1.00f);
    c[ImGuiCol_SliderGrab]          = ImVec4(0.34f, 0.48f, 0.75f, 1.00f);
    c[ImGuiCol_SliderGrabActive]    = ImVec4(0.40f, 0.55f, 0.85f, 1.00f);
    c[ImGuiCol_CheckMark]           = ImVec4(0.40f, 0.60f, 0.90f, 1.00f);
    c[ImGuiCol_Tab]                 = ImVec4(0.14f, 0.18f, 0.28f, 1.00f);
    c[ImGuiCol_TabHovered]          = ImVec4(0.26f, 0.36f, 0.58f, 0.80f);
    c[ImGuiCol_TabActive]           = ImVec4(0.22f, 0.30f, 0.50f, 1.00f);
    c[ImGuiCol_DockingPreview]      = ImVec4(0.26f, 0.36f, 0.58f, 0.70f);
    c[ImGuiCol_Separator]           = ImVec4(0.20f, 0.22f, 0.30f, 1.00f);
    c[ImGuiCol_PlotHistogram]       = ImVec4(0.34f, 0.55f, 0.85f, 1.00f);
    c[ImGuiCol_PlotLines]           = ImVec4(0.40f, 0.70f, 1.00f, 1.00f);

    ImGui_ImplGlfw_InitForOpenGL(g_window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    buildTurboLUT();
    initShaders();
    glEnable(GL_PROGRAM_POINT_SIZE);

    return true;
}

bool shouldContinue() {
    return g_window && !glfwWindowShouldClose(g_window);
}

void beginFrame() {
    glfwPollEvents();
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Full-screen dockspace
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::SetNextWindowViewport(vp->ID);
    ImGuiWindowFlags dock_flags = ImGuiWindowFlags_NoDocking |
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
        ImGuiWindowFlags_MenuBar;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin("DockSpace", nullptr, dock_flags);
    ImGui::PopStyleVar(3);

    ImGuiID dockspace_id = ImGui::GetID("MainDockspace");
    ImGui::DockSpace(dockspace_id, ImVec2(0, 0), ImGuiDockNodeFlags_None);

    // Set up initial dock layout on first frame
    if (g_first_frame) {
        g_first_frame = false;
        ImGui::DockBuilderRemoveNode(dockspace_id);
        ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(dockspace_id, vp->WorkSize);

        // Split: top row (60%) and bottom row (40%)
        ImGuiID dock_top, dock_bottom;
        ImGui::DockBuilderSplitNode(dockspace_id, ImGuiDir_Up, 0.55f,
                                    &dock_top, &dock_bottom);

        // Top row: Color | Depth | Raycast (3 equal columns)
        ImGuiID dock_top_left, dock_top_mid_right;
        ImGui::DockBuilderSplitNode(dock_top, ImGuiDir_Left, 0.333f,
                                    &dock_top_left, &dock_top_mid_right);
        ImGuiID dock_top_mid, dock_top_right;
        ImGui::DockBuilderSplitNode(dock_top_mid_right, ImGuiDir_Left, 0.5f,
                                    &dock_top_mid, &dock_top_right);

        // Bottom row: 3D View (50%) | Trajectory (25%) | Controls (25%)
        ImGuiID dock_bot_left, dock_bot_right_area;
        ImGui::DockBuilderSplitNode(dock_bottom, ImGuiDir_Left, 0.50f,
                                    &dock_bot_left, &dock_bot_right_area);
        ImGuiID dock_bot_mid, dock_bot_right;
        ImGui::DockBuilderSplitNode(dock_bot_right_area, ImGuiDir_Left, 0.50f,
                                    &dock_bot_mid, &dock_bot_right);

        // Dock windows into slots
        ImGui::DockBuilderDockWindow("Color Image", dock_top_left);
        ImGui::DockBuilderDockWindow("Depth Map", dock_top_mid);
        ImGui::DockBuilderDockWindow("Raycast Model", dock_top_right);
        ImGui::DockBuilderDockWindow("3D View", dock_bot_left);
        ImGui::DockBuilderDockWindow("Trajectory (Top-Down)", dock_bot_mid);
        ImGui::DockBuilderDockWindow("Controls & Stats", dock_bot_right);

        ImGui::DockBuilderFinish(dockspace_id);
    }

    // Menu bar
    if (ImGui::BeginMenuBar()) {
        if (ImGui::BeginMenu("View")) {
            ImGui::MenuItem("Color Image", nullptr, nullptr);
            ImGui::MenuItem("Depth Map", nullptr, nullptr);
            ImGui::MenuItem("Raycast Model", nullptr, nullptr);
            ImGui::MenuItem("3D View", nullptr, nullptr);
            ImGui::MenuItem("Trajectory", nullptr, nullptr);
            ImGui::MenuItem("Controls", nullptr, nullptr);
            ImGui::EndMenu();
        }
        ImGui::EndMenuBar();
    }
    ImGui::End();
}

void renderColorPanel(Texture& tex) {
    imagePanel("Color Image", tex);
}

void renderDepthPanel(Texture& tex) {
    imagePanel("Depth Map", tex);
}

void renderRaycastPanel(Texture& tex) {
    imagePanel("Raycast Model", tex);
}

void renderTrajectoryPanel(const std::vector<Eigen::Matrix4f>& poses,
                           int current_frame) {
    ImGui::Begin("Trajectory (Top-Down)");
    ImVec2 avail = ImGui::GetContentRegionAvail();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    ImVec2 p = ImGui::GetCursorScreenPos();

    float size = std::min(avail.x, avail.y) - 10;
    if (size < 50) { ImGui::End(); return; }

    // Find bounds of trajectory
    float minx = 1e9f, maxx = -1e9f, minz = 1e9f, maxz = -1e9f;
    for (auto& pose : poses) {
        float x = pose(0, 3), z = pose(2, 3);
        minx = std::min(minx, x); maxx = std::max(maxx, x);
        minz = std::min(minz, z); maxz = std::max(maxz, z);
    }
    float rangex = maxx - minx, rangez = maxz - minz;
    float range = std::max(rangex, rangez) * 1.2f;
    if (range < 0.01f) range = 1.0f;
    float cmx = (minx + maxx) * 0.5f, cmz = (minz + maxz) * 0.5f;

    auto project = [&](float x, float z) -> ImVec2 {
        float px = p.x + 5 + (x - cmx + range*0.5f) / range * size;
        float py = p.y + 5 + (z - cmz + range*0.5f) / range * size;
        return ImVec2(px, py);
    };

    // Background
    draw->AddRectFilled(p, ImVec2(p.x + size + 10, p.y + size + 10),
                        IM_COL32(15, 15, 20, 255), 4.0f);

    // Grid lines
    for (int i = 0; i <= 4; i++) {
        float t = i / 4.0f;
        float wx = cmx - range*0.5f + t * range;
        float wz = cmz - range*0.5f + t * range;
        ImVec2 a = project(wx, cmz - range*0.5f);
        ImVec2 b = project(wx, cmz + range*0.5f);
        draw->AddLine(a, b, IM_COL32(40, 40, 50, 255));
        ImVec2 c = project(cmx - range*0.5f, wz);
        ImVec2 d = project(cmx + range*0.5f, wz);
        draw->AddLine(c, d, IM_COL32(40, 40, 50, 255));
    }

    // Draw trajectory line segments with gradient color
    int n = (int)poses.size();
    for (int i = 1; i < n; i++) {
        float t = (float)i / std::max(1, n - 1);
        uint8_t r = (uint8_t)(80 + 175 * t);
        uint8_t g = (uint8_t)(140 + 80 * (1.0f - t));
        uint8_t b = (uint8_t)(220 * (1.0f - t) + 50);
        ImVec2 a = project(poses[i-1](0,3), poses[i-1](2,3));
        ImVec2 bb = project(poses[i](0,3), poses[i](2,3));
        draw->AddLine(a, bb, IM_COL32(r, g, b, 255), 2.0f);
    }

    // Start marker (green circle)
    if (n > 0) {
        ImVec2 sp = project(poses[0](0,3), poses[0](2,3));
        draw->AddCircleFilled(sp, 5.0f, IM_COL32(80, 220, 100, 255));
    }
    // Current position marker (bright blue circle)
    if (current_frame >= 0 && current_frame < n) {
        ImVec2 cp = project(poses[current_frame](0,3), poses[current_frame](2,3));
        draw->AddCircleFilled(cp, 6.0f, IM_COL32(100, 160, 255, 255));
        draw->AddCircle(cp, 8.0f, IM_COL32(100, 160, 255, 128), 0, 2.0f);
    }

    // Labels
    char buf[32];
    snprintf(buf, sizeof(buf), "Frame %d/%d", current_frame, n);
    draw->AddText(ImVec2(p.x + 8, p.y + size - 10), IM_COL32(180, 180, 200, 255), buf);

    ImGui::Dummy(ImVec2(size + 10, size + 10));
    ImGui::End();
}

void renderControlsPanel(GuiParams& params, FrameStats& stats) {
    ImGui::Begin("Controls & Stats");

    // FPS section
    ImGui::TextColored(ImVec4(0.5f, 0.7f, 1.0f, 1.0f), "Performance");
    ImGui::Separator();

    g_fps_history[g_fps_offset] = stats.fps;
    g_fps_offset = (g_fps_offset + 1) % 120;

    char fps_label[32];
    snprintf(fps_label, sizeof(fps_label), "%.1f FPS", stats.fps);
    ImGui::PlotLines("##fps", g_fps_history, 120, g_fps_offset,
                     fps_label, 0.0f, 60.0f, ImVec2(-1, 60));

    ImGui::Spacing();

    // Per-stage timing bars
    float total = std::max(1.0f, stats.time_total_ms);
    auto timingBar = [&](const char* name, float ms, ImVec4 color) {
        float frac = ms / total;
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram,
                              ImVec4(color.x, color.y, color.z, 1.0f));
        char buf[64];
        snprintf(buf, sizeof(buf), "%.1f ms", ms);
        ImGui::ProgressBar(frac, ImVec2(-1, 18), buf);
        ImGui::PopStyleColor();
        ImGui::SameLine(0, 8);
        ImGui::Text("%s", name);
    };

    timingBar("Measurement", stats.time_measurement_ms, ImVec4(0.3f, 0.7f, 0.4f, 1));
    timingBar("ICP", stats.time_icp_ms, ImVec4(0.8f, 0.5f, 0.2f, 1));
    timingBar("Integration", stats.time_integration_ms, ImVec4(0.3f, 0.5f, 0.9f, 1));
    timingBar("Raycast", stats.time_raycast_ms, ImVec4(0.7f, 0.3f, 0.6f, 1));

    ImGui::Spacing();
    ImGui::Spacing();

    // Frame info
    ImGui::TextColored(ImVec4(0.5f, 0.7f, 1.0f, 1.0f), "Frame");
    ImGui::Separator();
    ImGui::Text("Frame: %d / %d", stats.frame_idx, stats.total_frames);

    // Progress bar
    float progress = stats.total_frames > 0 ?
        (float)stats.frame_idx / stats.total_frames : 0.0f;
    ImGui::ProgressBar(progress, ImVec2(-1, 16));

    ImGui::Spacing();
    ImGui::Spacing();

    // Pose display
    ImGui::TextColored(ImVec4(0.5f, 0.7f, 1.0f, 1.0f), "Camera Pose");
    ImGui::Separator();
    const auto& P = stats.current_pose;
    ImGui::Text("T: (%.3f, %.3f, %.3f)", P(0,3), P(1,3), P(2,3));

    ImGui::Spacing();
    ImGui::Spacing();

    // Controls
    ImGui::TextColored(ImVec4(0.5f, 0.7f, 1.0f, 1.0f), "Controls");
    ImGui::Separator();

    if (ImGui::Button(params.paused ? "  Resume  " : "  Pause  ",
                      ImVec2(120, 30))) {
        params.paused = !params.paused;
    }
    ImGui::SameLine();
    if (ImGui::Button("  Step  ", ImVec2(80, 30))) {
        params.step_once = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("  Export Mesh  ", ImVec2(120, 30))) {
        params.request_export = true;
    }

    ImGui::Spacing();
    ImGui::SliderFloat("Truncation", &params.truncation, 0.01f, 0.2f, "%.3f m");

    ImGui::Spacing();
    ImGui::Spacing();

    // Keyboard shortcuts help
    ImGui::TextColored(ImVec4(0.4f, 0.4f, 0.5f, 1.0f), "Shortcuts:");
    ImGui::TextColored(ImVec4(0.4f, 0.4f, 0.5f, 1.0f),
                       "  Space=Pause  N=Step  E=Export");

    ImGui::End();
}

void render3DView(const float* vertices, const float* normals,
                  int num_points,
                  const std::vector<Eigen::Matrix4f>& poses,
                  int current_frame) {
    ImGui::Begin("3D View");
    ImVec2 avail = ImGui::GetContentRegionAvail();
    ImVec2 pos = ImGui::GetCursorScreenPos();
    int vw = (int)avail.x, vh = (int)avail.y;
    if (vw < 10 || vh < 10) { ImGui::End(); return; }

    // Handle orbit controls when hovering this panel
    if (ImGui::IsWindowHovered()) {
        ImGuiIO& io = ImGui::GetIO();
        // Scroll to zoom
        if (io.MouseWheel != 0.0f) {
            g_orbit_dist -= io.MouseWheel * 0.3f;
            g_orbit_dist = std::max(0.5f, std::min(20.0f, g_orbit_dist));
        }
        // Left drag to rotate
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Left) && !io.KeyShift) {
            ImVec2 d = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
            g_orbit_yaw   += d.x * 0.3f;
            g_orbit_pitch += d.y * 0.3f;
            g_orbit_pitch = std::max(-89.0f, std::min(89.0f, g_orbit_pitch));
            ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
        }
        // Middle drag (or shift+left) to pan
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle) ||
            (ImGui::IsMouseDragging(ImGuiMouseButton_Left) && io.KeyShift)) {
            ImGuiMouseButton btn = io.KeyShift ? ImGuiMouseButton_Left : ImGuiMouseButton_Middle;
            ImVec2 d = ImGui::GetMouseDragDelta(btn);
            float scale = g_orbit_dist * 0.002f;
            g_orbit_cx -= d.x * scale;
            g_orbit_cy += d.y * scale;
            ImGui::ResetMouseDragDelta(btn);
        }
    }

    // Create FBO for 3D rendering
    static GLuint fbo = 0, fbo_tex = 0, fbo_depth = 0;
    static int fbo_w = 0, fbo_h = 0;

    if (fbo == 0 || fbo_w != vw || fbo_h != vh) {
        if (fbo) { glDeleteFramebuffers(1, &fbo); glDeleteTextures(1, &fbo_tex); glDeleteRenderbuffers(1, &fbo_depth); }
        fbo_w = vw; fbo_h = vh;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);

        glGenTextures(1, &fbo_tex);
        glBindTexture(GL_TEXTURE_2D, fbo_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, vw, vh, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fbo_tex, 0);

        glGenRenderbuffers(1, &fbo_depth);
        glBindRenderbuffer(GL_RENDERBUFFER, fbo_depth);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, vw, vh);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, fbo_depth);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    // Render 3D scene to FBO
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, vw, vh);
    glClearColor(0.08f, 0.08f, 0.12f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);

    float yaw_r = g_orbit_yaw * 3.14159f / 180.0f;
    float pitch_r = g_orbit_pitch * 3.14159f / 180.0f;
    float ex = g_orbit_cx + g_orbit_dist * cosf(pitch_r) * sinf(yaw_r);
    float ey = g_orbit_cy + g_orbit_dist * sinf(pitch_r);
    float ez = g_orbit_cz + g_orbit_dist * cosf(pitch_r) * cosf(yaw_r);

    Mat4 view = Mat4::lookAt(ex, ey, ez, g_orbit_cx, g_orbit_cy, g_orbit_cz,
                             0, 1, 0);
    Mat4 proj = Mat4::perspective(0.8f, (float)vw / vh, 0.1f, 50.0f);
    Mat4 mvp = proj * view;

    // Draw grid
    {
        std::vector<float> gridLines;
        for (int i = -5; i <= 5; i++) {
            float fi = (float)i;
            // X-axis lines
            gridLines.insert(gridLines.end(), {fi, 0, -5, 0.15f, 0.15f, 0.2f});
            gridLines.insert(gridLines.end(), {fi, 0,  5, 0.15f, 0.15f, 0.2f});
            // Z-axis lines
            gridLines.insert(gridLines.end(), {-5, 0, fi, 0.15f, 0.15f, 0.2f});
            gridLines.insert(gridLines.end(), { 5, 0, fi, 0.15f, 0.15f, 0.2f});
        }
        glUseProgram(g_shader_line);
        glUniformMatrix4fv(glGetUniformLocation(g_shader_line, "uMVP"), 1, GL_FALSE, mvp.m);
        glBindVertexArray(g_line_vao);
        glBindBuffer(GL_ARRAY_BUFFER, g_line_vbo);
        glBufferData(GL_ARRAY_BUFFER, gridLines.size() * sizeof(float),
                     gridLines.data(), GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void*)12);
        glDrawArrays(GL_LINES, 0, (int)gridLines.size() / 6);
    }

    // Draw point cloud
    if (vertices && normals && num_points > 0) {
        // Interleave vertex + normal data (subsample every 4th point)
        int stride = 4;
        int sub_count = (num_points + stride - 1) / stride;
        std::vector<float> pc_data(sub_count * 6);
        int actual = 0;
        for (int i = 0; i < num_points; i += stride) {
            float vx = vertices[i*3+0], vy = vertices[i*3+1], vz = vertices[i*3+2];
            float nx = normals[i*3+0], ny = normals[i*3+1], nz = normals[i*3+2];
            if (std::isnan(vx) || std::isnan(vy) || std::isnan(vz)) continue;
            if (std::isnan(nx) || std::isnan(ny) || std::isnan(nz)) continue;
            pc_data[actual*6+0] = vx; pc_data[actual*6+1] = vy; pc_data[actual*6+2] = vz;
            pc_data[actual*6+3] = nx; pc_data[actual*6+4] = ny; pc_data[actual*6+5] = nz;
            actual++;
        }

        if (actual > 0) {
            float normalMat[9];
            extractNormalMat(view, normalMat);

            glUseProgram(g_shader_pc);
            glUniformMatrix4fv(glGetUniformLocation(g_shader_pc, "uMVP"), 1, GL_FALSE, mvp.m);
            glUniformMatrix3fv(glGetUniformLocation(g_shader_pc, "uNormalMat"), 1, GL_FALSE, normalMat);

            glBindVertexArray(g_pointcloud_vao);
            glBindBuffer(GL_ARRAY_BUFFER, g_pointcloud_vbo);
            glBufferData(GL_ARRAY_BUFFER, actual * 6 * sizeof(float),
                         pc_data.data(), GL_DYNAMIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void*)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void*)12);
            glDrawArrays(GL_POINTS, 0, actual);
        }
        g_num_pc_points = actual;
    }

    // Draw camera trajectory
    if (!poses.empty()) {
        int np = (int)poses.size();
        std::vector<float> traj_data(np * 6);
        for (int i = 0; i < np; i++) {
            float t = (float)i / std::max(1, np - 1);
            traj_data[i*6+0] = poses[i](0, 3);
            traj_data[i*6+1] = poses[i](1, 3);
            traj_data[i*6+2] = poses[i](2, 3);
            traj_data[i*6+3] = 0.3f + 0.7f * t;   // red channel
            traj_data[i*6+4] = 0.6f * (1.0f - t) + 0.2f;
            traj_data[i*6+5] = 0.9f * (1.0f - t) + 0.1f;
        }

        glUseProgram(g_shader_line);
        glUniformMatrix4fv(glGetUniformLocation(g_shader_line, "uMVP"), 1, GL_FALSE, mvp.m);
        glBindVertexArray(g_line_vao);
        glBindBuffer(GL_ARRAY_BUFFER, g_line_vbo);
        glBufferData(GL_ARRAY_BUFFER, traj_data.size() * sizeof(float),
                     traj_data.data(), GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void*)12);
        glLineWidth(2.0f);
        glDrawArrays(GL_LINE_STRIP, 0, np);

        // Draw current camera frustum
        if (current_frame >= 0 && current_frame < np) {
            const auto& P = poses[current_frame];
            float s = 0.08f;  // frustum size
            float fx_r = s, fy_r = s * 0.75f, fz_r = s * 1.5f;
            // Camera position
            float cx = P(0,3), cy = P(1,3), cz = P(2,3);
            // Frustum corners in camera frame, transformed to world
            float corners[4][3] = {
                {-fx_r, -fy_r, -fz_r}, { fx_r, -fy_r, -fz_r},
                { fx_r,  fy_r, -fz_r}, {-fx_r,  fy_r, -fz_r}
            };
            float wc[4][3];
            for (int j = 0; j < 4; j++) {
                wc[j][0] = P(0,0)*corners[j][0] + P(0,1)*corners[j][1] + P(0,2)*corners[j][2] + cx;
                wc[j][1] = P(1,0)*corners[j][0] + P(1,1)*corners[j][1] + P(1,2)*corners[j][2] + cy;
                wc[j][2] = P(2,0)*corners[j][0] + P(2,1)*corners[j][1] + P(2,2)*corners[j][2] + cz;
            }
            std::vector<float> frustum;
            auto addLine = [&](float x1, float y1, float z1, float x2, float y2, float z2,
                               float r, float g, float b) {
                frustum.insert(frustum.end(), {x1, y1, z1, r, g, b});
                frustum.insert(frustum.end(), {x2, y2, z2, r, g, b});
            };
            // Lines from camera center to corners
            for (int j = 0; j < 4; j++)
                addLine(cx, cy, cz, wc[j][0], wc[j][1], wc[j][2], 1.0f, 0.8f, 0.2f);
            // Rectangle connecting corners
            for (int j = 0; j < 4; j++) {
                int k = (j + 1) % 4;
                addLine(wc[j][0], wc[j][1], wc[j][2],
                        wc[k][0], wc[k][1], wc[k][2], 1.0f, 0.8f, 0.2f);
            }

            glBindBuffer(GL_ARRAY_BUFFER, g_line_vbo);
            glBufferData(GL_ARRAY_BUFFER, frustum.size() * sizeof(float),
                         frustum.data(), GL_DYNAMIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void*)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void*)12);
            glLineWidth(2.0f);
            glDrawArrays(GL_LINES, 0, (int)frustum.size() / 6);
        }
    }

    glDisable(GL_DEPTH_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // Display FBO as ImGui image (flip Y since OpenGL renders bottom-up)
    ImGui::Image((ImTextureID)(intptr_t)fbo_tex, ImVec2((float)vw, (float)vh),
                 ImVec2(0, 1), ImVec2(1, 0));
    ImGui::End();
}

void endFrame() {
    // Handle keyboard shortcuts
    ImGuiIO& io = ImGui::GetIO();
    if (!io.WantCaptureKeyboard) {
        if (ImGui::IsKeyPressed(ImGuiKey_Escape))
            glfwSetWindowShouldClose(g_window, GLFW_TRUE);
    }

    ImGui::Render();
    int dw, dh;
    glfwGetFramebufferSize(g_window, &dw, &dh);
    glViewport(0, 0, dw, dh);
    glClearColor(0.06f, 0.06f, 0.09f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(g_window);
}

void shutdown() {
    if (g_shader_pc) glDeleteProgram(g_shader_pc);
    if (g_shader_line) glDeleteProgram(g_shader_line);
    if (g_pointcloud_vao) glDeleteVertexArrays(1, &g_pointcloud_vao);
    if (g_pointcloud_vbo) glDeleteBuffers(1, &g_pointcloud_vbo);
    if (g_line_vao) glDeleteVertexArrays(1, &g_line_vao);
    if (g_line_vbo) glDeleteBuffers(1, &g_line_vbo);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    if (g_window) glfwDestroyWindow(g_window);
    glfwTerminate();
    g_window = nullptr;
}

}  // namespace gui
