#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <vector>

namespace face {
inline constexpr int camera_count = 3;
inline constexpr int patch_size = 14;

struct DepthPrediction {
    int width, height;
    std::array<std::vector<float>, camera_count> depth, confidence;
    // The camera decoder returns translation, an XYZW quaternion and V/H field of view.
    std::array<std::array<float, 9>, camera_count> camera;
};

class GiantDepth {
  public:
    explicit GiantDepth(const std::filesystem::path &checkpoint);
    ~GiantDepth();
    GiantDepth(GiantDepth &&) noexcept;
    GiantDepth &operator=(GiantDepth &&) noexcept;
    DepthPrediction predict(const std::vector<float> &rgb_nchw, int width, int height);

  private:
    struct Network;
    std::unique_ptr<Network> net_;
};
} // namespace face
