#pragma once

#include <array>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <vector>

namespace face {
namespace fs = std::filesystem;
using Json = nlohmann::json;
inline constexpr std::array<const char *, 3> names{"F", "L", "R"};

struct Mesh {
    std::vector<cv::Vec3d> xyz;
    std::vector<cv::Vec3i> faces;
    std::vector<cv::Point2d> uv;
};
struct Capture {
    cv::Mat photo, depth, confidence, valid, mask, grid_mask, face, hair, ear, envelope, limit;
    cv::Matx33d intrinsic, frame;
    cv::Matx44d pose;
    std::vector<cv::Point2d> landmarks;
};
using Captures = std::array<Capture, 3>;

std::string sha256(const fs::path &path);
Json read_json(const fs::path &path);
void write_json(const fs::path &path, const Json &record);
void archive_texture(const fs::path &directory);
Mesh load_mesh(const fs::path &path);
Captures load_captures(const fs::path &prepared, const fs::path &depth, const fs::path &jaw = {});
void export_mesh(const Mesh &mesh, const std::vector<cv::Vec3f> &normals, const fs::path &output);

inline cv::Vec3d camera_point(const cv::Matx44d &pose, cv::Vec3d p) {
    const auto q = pose * cv::Vec4d(p[0], p[1], p[2], 1);
    return {q[0], q[1], q[2]};
}
inline cv::Point2d pixel(const cv::Matx33d &k, cv::Vec3d p) {
    const auto q = k * p;
    return {q[0] / std::max(1e-8, q[2]), q[1] / std::max(1e-8, q[2])};
}
inline double fade(double a, double b, double x) {
    const auto t = std::clamp((x - a) / (b - a), 0., 1.);
    return t * t * (3 - 2 * t);
}
} // namespace face
