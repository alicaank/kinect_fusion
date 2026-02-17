cmake_minimum_required(VERSION 3.18)
project(kinect_fusion LANGUAGES CXX CUDA)

# ==============================================================================
# Build configuration
# ==============================================================================
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Auto-detect GPU architecture if not specified
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# ==============================================================================
# Dependencies
# ==============================================================================
find_package(CUDA REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(glfw3 3.3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)

# Optional: OpenMP for parallel mesh extraction
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    link_libraries(OpenMP::OpenMP_CXX)
endif()

# cxxopts (header-only CLI parser)
set(LIBRARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Libs CACHE PATH "Path to external libs")
set(CXXOPTS_INCLUDE_DIR ${LIBRARY_DIR}/cxxopts/include CACHE PATH "Path to cxxopts headers")

# Dear ImGui (vendored)
set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/imgui)
set(IMGUI_SOURCES
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

# ==============================================================================
# Source files
# ==============================================================================
set(CUDA_SOURCES
    src/cuda/pose_estimation.cu
    src/cuda/raycasting.cu
    src/cuda/surface_measurement.cu
    src/cuda/tsdf_integration.cu
)

set(CPP_SOURCES
    src/FreeImageHelper.cpp
    src/TSDFVolume.cpp
    src/Volume.cpp
)

# main.cpp includes .cuh headers — compile as CUDA
set_source_files_properties(src/main.cpp PROPERTIES LANGUAGE CUDA)
# gui.cpp is pure C++ (OpenGL + ImGui, no CUDA)
set_source_files_properties(src/gui.cpp PROPERTIES LANGUAGE CXX)

# ==============================================================================
# Build target
# ==============================================================================
add_executable(kinect_fusion
    src/main.cpp
    src/gui.cpp
    ${CUDA_SOURCES}
    ${CPP_SOURCES}
    ${IMGUI_SOURCES}
)

set_target_properties(kinect_fusion PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

target_compile_options(kinect_fusion PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -diag-suppress=20012>
)

target_include_directories(kinect_fusion PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
    ${CXXOPTS_INCLUDE_DIR}
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
)

target_link_libraries(kinect_fusion PRIVATE
    Eigen3::Eigen
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
    freeimage
    glfw
    OpenGL::GL
    GLEW::GLEW
)
