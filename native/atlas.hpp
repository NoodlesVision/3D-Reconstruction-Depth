#pragma once
#include "surface_data.hpp"

namespace face {
struct BakedSurface {
    Mesh mesh;
    std::vector<cv::Vec3f> normals;
    cv::Mat texture, ownership;
    Json report;
};
BakedSurface bake(Mesh mesh, const Captures &views);
cv::Mat mesh_depth(const Mesh &mesh, const Capture &view);
Json compare_capture(const BakedSurface &baked, const Captures &views, const fs::path &output);
void deliver(const BakedSurface &baked, const Captures &views, const fs::path &prepared, const fs::path &web,
             const fs::path &output);
} // namespace face
