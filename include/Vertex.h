#pragma once

#include "Eigen.h"

struct Vertex {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Vector4f position;  
    Vector4uc color; 
};
