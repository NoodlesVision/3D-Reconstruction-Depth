#include "giant.hpp"

#include <archive.h>
#include <archive_entry.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <openssl/evp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr const char *revision = "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19";
constexpr const char *checksum = "1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001";
constexpr std::array<const char *, 3> view_names{"F", "L", "R"};

std::string digest(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!state || !EVP_DigestInit_ex(state.get(), EVP_sha256(), nullptr))
        throw std::runtime_error("Cannot initialize SHA-256");
    std::vector<char> block(1 << 20);
    while (input.read(block.data(), block.size()) || input.gcount())
        if (!EVP_DigestUpdate(state.get(), block.data(), input.gcount()))
            throw std::runtime_error("SHA-256 update failed");
    if (input.bad())
        throw std::runtime_error("Cannot read " + path.string());
    unsigned char result[32];
    if (!EVP_DigestFinal_ex(state.get(), result, nullptr))
        throw std::runtime_error("SHA-256 finalization failed");
    std::string hex;
    for (auto b : result) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

void write_npy(archive *out, std::string name, const std::string &dtype, const std::string &shape,
               const void *data, std::size_t size) {
    std::string header = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (" + shape + "), }";
    header.append(64 - (10 + header.size()) % 64 - 1, ' ');
    header += '\n';
    const std::array<std::uint8_t, 10> prefix{
        0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, std::uint8_t(header.size()), std::uint8_t(header.size() >> 8)};
    std::unique_ptr<archive_entry, decltype(&archive_entry_free)> entry(archive_entry_new(),
                                                                        archive_entry_free);
    if (!entry)
        throw std::runtime_error("Cannot create ZIP entry");
    name += ".npy";
    archive_entry_set_pathname(entry.get(), name.c_str());
    archive_entry_set_filetype(entry.get(), AE_IFREG);
    archive_entry_set_perm(entry.get(), 0644);
    archive_entry_set_size(entry.get(), prefix.size() + header.size() + size);
    if (archive_write_header(out, entry.get()) != ARCHIVE_OK ||
        archive_write_data(out, prefix.data(), prefix.size()) != static_cast<la_ssize_t>(prefix.size()) ||
        archive_write_data(out, header.data(), header.size()) != static_cast<la_ssize_t>(header.size()) ||
        archive_write_data(out, data, size) != static_cast<la_ssize_t>(size) ||
        archive_write_finish_entry(out) != ARCHIVE_OK)
        throw std::runtime_error("Cannot write " + name);
}

cv::Matx44d extrinsics(const std::array<float, 9> &camera) {
    const auto [tx, ty, tz, x, y, z, w, fovy, fovx] = camera;
    const auto norm = x * x + y * y + z * z + w * w;
    if (!std::isfinite(norm) || norm <= 0 || fovy <= 0 || fovx <= 0)
        throw std::runtime_error("Invalid camera prediction");
    const auto s = 2 / norm;
    const cv::Matx33f rotation(1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w),
                               s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w),
                               s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y));
    const auto camera_translation = -rotation.t() * cv::Vec3f(tx, ty, tz);
    auto pose = cv::Matx44d::eye();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column)
            pose(row, column) = rotation(column, row);
        pose(row, 3) = camera_translation[row];
    }
    return pose;
}

Json write_depth(const fs::path &output, const face::DepthPrediction &pred, cv::Size native, int view) {
    const auto w = pred.width, h = pred.height;
    const auto &camera = pred.camera[view];
    const auto pose = extrinsics(camera);
    const cv::Matx33d intrinsics((.5f * w) / std::max(1e-6f, std::tan(camera[8] / 2)), 0, w / 2., 0,
                                 (.5f * h) / std::max(1e-6f, std::tan(camera[7] / 2)), h / 2., 0, 0, 1);
    const double sx = double(w) / native.width, sy = double(h) / native.height;
    const cv::Matx33d frame(sx, 0, (sx - 1) / 2, 0, sy, (sy - 1) / 2, 0, 0, 1);
    const auto count = std::size_t(w) * h;
    std::vector<std::uint8_t> valid(count);
    std::vector<float> sample;
    sample.reserve(count);
    for (std::size_t j = 0; j < count; ++j) {
        const auto d = pred.depth[view][j], c = pred.confidence[view][j];
        if (std::isfinite(d) && d > 0 && std::isfinite(c) && c > 0) {
            valid[j] = true;
            sample.push_back(d);
        }
    }
    if (sample.size() < .9 * count)
        throw std::runtime_error("Insufficient valid DA3 depth");
    std::unique_ptr<archive, decltype(&archive_write_free)> zip(archive_write_new(), archive_write_free);
    if (!zip || archive_write_set_format_zip(zip.get()) != ARCHIVE_OK ||
        archive_write_open_filename(zip.get(), output.c_str()) != ARCHIVE_OK)
        throw std::runtime_error("Cannot open " + output.string());
    const auto shape = std::to_string(h) + ", " + std::to_string(w);
    write_npy(zip.get(), "depth", "<f4", shape, pred.depth[view].data(), count * sizeof(float));
    write_npy(zip.get(), "confidence", "<f4", shape, pred.confidence[view].data(), count * sizeof(float));
    write_npy(zip.get(), "valid", "|b1", shape, valid.data(), count);
    write_npy(zip.get(), "intrinsics", "<f8", "3, 3", intrinsics.val, sizeof(intrinsics.val));
    write_npy(zip.get(), "native_to_frame", "<f8", "3, 3", frame.val, sizeof(frame.val));
    write_npy(zip.get(), "world_to_camera", "<f8", "4, 4", pose.val, sizeof(pose.val));
    write_npy(zip.get(), "predicted_world_to_camera", "<f8", "4, 4", pose.val, sizeof(pose.val));
    const std::int64_t native_w = native.width, native_h = native.height;
    write_npy(zip.get(), "native_width", "<i8", "", &native_w, sizeof(native_w));
    write_npy(zip.get(), "native_height", "<i8", "", &native_h, sizeof(native_h));
    if (archive_write_close(zip.get()) != ARCHIVE_OK)
        throw std::runtime_error("Cannot close " + output.string());
    std::sort(sample.begin(), sample.end());
    Json range = Json::array();
    for (double quantile : {.01, .50, .99}) {
        const auto position = quantile * (sample.size() - 1);
        const auto first = std::size_t(position);
        range.push_back(sample[first] + (position - first) * (sample[first + 1] - sample[first]));
    }
    return {{"estimated_pixels", sample.size()}, {"relative_depth_p01_p50_p99", range}};
}

struct TripletInput {
    cv::Size native, inference;
    std::vector<float> nchw;
};
TripletInput photos(const std::array<fs::path, 3> &files, int target) {
    constexpr std::array<float, 3> mean{.485f, .456f, .406f}, deviation{.229f, .224f, .225f};
    TripletInput result;
    for (const auto &path : files) {
        auto photo = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (photo.empty())
            throw std::runtime_error("Cannot decode " + path.string());
        if (result.native.empty())
            result.native = photo.size();
        if (result.native != photo.size())
            throw std::runtime_error("The three views must share dimensions");
        const double scale = double(target) / std::max(photo.cols, photo.rows);
        const cv::Size resized(std::max(1, cvRound(photo.cols * scale)),
                               std::max(1, cvRound(photo.rows * scale)));
        cv::resize(photo, photo, resized, 0, 0, scale > 1 ? cv::INTER_CUBIC : cv::INTER_AREA);
        const auto multiple = [](int n) {
            return std::max(face::patch_size, (n + face::patch_size / 2) / face::patch_size * face::patch_size);
        };
        result.inference = {multiple(resized.width), multiple(resized.height)};
        if (resized != result.inference)
            cv::resize(photo, photo, result.inference, 0, 0,
                       result.inference.width > resized.width || result.inference.height > resized.height
                           ? cv::INTER_CUBIC
                           : cv::INTER_AREA);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < photo.rows; ++y)
                for (int x = 0; x < photo.cols; ++x)
                    result.nchw.push_back((photo.at<cv::Vec3b>(y, x)[2 - c] / 255.f - mean[c]) / deviation[c]);
    }
    return result;
}

void estimate(const fs::path &checkpoint, const fs::path &output, const std::array<fs::path, 3> &input,
              int resolution) {
    if (fs::exists(output) || fs::is_symlink(output))
        throw std::runtime_error("Choose a new output directory");
    if (digest(checkpoint) != checksum)
        throw std::runtime_error("Expected the official DA3-GIANT-1.1 revision " + std::string(revision));
    const auto batch = photos(input, resolution);
    const auto device = std::chrono::steady_clock::now();
    face::GiantDepth engine(checkpoint);
    const auto begin = std::chrono::steady_clock::now();
    const auto answer = engine.predict(batch.nchw, batch.inference.width, batch.inference.height);
    const auto end = std::chrono::steady_clock::now();
    fs::create_directories(output);
    Json report{{"algorithm", "depth-anything/DA3-GIANT-1.1"},
                {"checkpoint_revision", revision},
                {"engine", "C++ CUDA, cuBLAS, cuDNN, FP32"},
                {"reference_view_strategy", "first"},
                {"depth_unit", "relative"},
                {"full_frame_resize_only", true},
                {"native_size_wh", {batch.native.width, batch.native.height}},
                {"inference_size_wh", {answer.width, answer.height}},
                {"load_seconds", std::chrono::duration<double>(begin - device).count()},
                {"seconds", std::chrono::duration<double>(end - begin).count()}};
    for (int i = 0; i < face::camera_count; ++i) {
        const auto name = std::string(view_names[i]);
        auto info = write_depth(output / (name + ".npz"), answer, batch.native, i);
        info["source_sha256"] = digest(input[i]);
        report["views"][name] = info;
    }
    std::ofstream json(output / "report.json");
    json.exceptions(std::ios::failbit | std::ios::badbit);
    json << report.dump(2) << '\n';
    std::cout << output << " (" << answer.width << 'x' << answer.height << ", " << report["seconds"] << " s)\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 6 && argc != 7) {
            std::cerr << "Usage: da3-depth checkpoint.safetensors output-dir F.jpg L.jpg R.jpg [resolution]\n";
            return 2;
        }
        const int size = argc == 7 ? std::stoi(argv[6]) : 896;
        if (size < 224 || size > 1120)
            throw std::runtime_error("Resolution must be in [224,1120]");
        estimate(argv[1], argv[2], {argv[3], argv[4], argv[5]}, size);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
