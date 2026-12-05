#include "face3d/texture_v3.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
constexpr int stripe_rows = 64;
constexpr int control_limit = 1536;
constexpr int native_limit = 32767;

void read_exact(std::istream &stream, void *data, std::size_t bytes) {
    if (!stream.read(static_cast<char *>(data), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Truncated V3 input");
    }
}

cv::Mat read_matrix(std::istream &stream, cv::Size size, int type) {
    cv::Mat block(size, type);
    read_exact(stream, block.ptr(), block.total() * block.elemSize());
    return block;
}

bool valid_size(cv::Size size, int limit) {
    return std::min(size.width, size.height) >= 8 && std::max(size.width, size.height) <= limit;
}

void apply_overlay(char *const paths[]) {
    std::ifstream control(paths[0], std::ios::binary);
    std::ifstream source(paths[1], std::ios::binary);
    if (!control || !source) {
        throw std::runtime_error("Unable to open V3 inputs");
    }

    std::array<std::int32_t, 4> sizes{};
    read_exact(control, sizes.data(), sizes.size() * sizeof(sizes.front()));
    const cv::Size small(sizes[0], sizes[1]), native(sizes[2], sizes[3]);
    if (!valid_size(small, control_limit) || !valid_size(native, native_limit - 1)) {
        throw std::runtime_error("Invalid V3 canvas dimensions");
    }
    std::array<cv::Mat, 3> observations;
    for (auto &image : observations) {
        image = read_matrix(control, small, CV_8UC4);
    }
    const auto ownership = read_matrix(control, small, CV_16S);
    const auto correction = read_matrix(control, small, CV_32FC3);
    if (control.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected data after the V3 control fields");
    }

    cv::setNumThreads(3);
    face3d::TextureV3Options options;
    options.threads = 3;
    options.collect_timings = true;
    const auto fields = face3d::solve_texture_v3(observations, ownership, correction, options);
    const face3d::V3DisplayApplication apply(fields, native);
    std::ofstream output(paths[2], std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to open the V3 output atlas");
    }
    for (int row = 0; row < native.height; row += stripe_rows) {
        const cv::Size size(native.width, std::min(stripe_rows, native.height - row));
        const auto raw = read_matrix(source, size, CV_8UC4);
        const auto baseline = read_matrix(source, size, CV_8UC4);
        const auto labels = read_matrix(source, size, CV_16S);
        const auto corrected = apply.apply(raw, baseline, labels, row);
        const auto bytes = static_cast<std::streamsize>(corrected.total() * corrected.elemSize());
        if (!output.write(reinterpret_cast<const char *>(corrected.ptr()), bytes)) {
            throw std::runtime_error("Unable to write the V3 output atlas");
        }
    }
    if (source.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected data after the V3 native input");
    }
    output.close();
    if (!output) {
        throw std::runtime_error("Unable to finish the V3 output atlas");
    }
    std::ofstream report(paths[3]);
    report << fields.report.dump(2) << '\n';
    report.close();
    if (!report) {
        throw std::runtime_error("Unable to write the V3 solver report");
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 5) {
        std::cerr << "Usage: sdk190_v3_overlay CONTROL NATIVE CORRECTED REPORT\n";
        return 2;
    }
    try {
        apply_overlay(argv + 1);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
