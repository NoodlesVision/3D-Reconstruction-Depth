#pragma once
#include "surface_data.hpp"

namespace face {
struct RadialSurface {
    Mesh mesh;
    std::array<cv::Mat, 3> measured_jaw;
    Json report;
};
RadialSurface fuse_depth(const Captures &views, int target = 178000);
} // namespace face
