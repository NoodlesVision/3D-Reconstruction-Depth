#include "atlas.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <fstream>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace face {
namespace {
template <int N> Json matrix(const cv::Matx<double, N, N> &value) {
    Json output = Json::array();
    for (int i = 0; i < N; ++i) {
        std::vector<double> row(value.val + i * N, value.val + (i + 1) * N);
        output.push_back(row);
    }
    return output;
}

void replace(std::string &text, const std::string &old, const std::string &newer) {
    for (auto i = text.find(old); i != std::string::npos; i = text.find(old, i + newer.size()))
        text.replace(i, old.size(), newer);
}

Json mesh_checks(const Mesh &mesh) {
    struct Edge {
        int count = 0, winding = 0;
    };
    std::unordered_map<std::uint64_t, Edge> edges;
    edges.reserve(2 * mesh.faces.size());
    std::vector<int> parent(mesh.xyz.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](int v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    for (auto f : mesh.faces) {
        const auto a = mesh.xyz[f[0]], b = mesh.xyz[f[1]], c = mesh.xyz[f[2]];
        const double area = cv::norm((b - a).cross(c - a));
        if (area <= 0 || !std::isfinite(area))
            throw std::runtime_error("Degenerate mesh triangle");
        for (int i = 0; i < 3; ++i) {
            const auto x = f[i], y = f[(i + 1) % 3];
            const auto key = (std::uint64_t(std::min(x, y)) << 32) | std::uint32_t(std::max(x, y));
            auto &e = edges[key];
            ++e.count;
            e.winding += x < y ? 1 : -1;
            parent[root(y)] = root(x);
        }
    }
    int components = 0;
    for (std::size_t i = 0; i < parent.size(); ++i)
        components += root(i) == int(i);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int> rim(mesh.xyz.size());
    int rim_edges = 0;
    for (const auto &[key, e] : edges) {
        if (e.count > 2 || (e.count == 2 && e.winding))
            throw std::runtime_error("Nonmanifold edge or invalid winding");
        if (e.count == 1) {
            const int a = key >> 32, b = key & 0xffffffff;
            ++rim[a];
            ++rim[b];
            ++rim_edges;
            parent[root(b)] = root(a);
        }
    }
    int open = 0;
    for (std::size_t i = 0; i < rim.size(); ++i)
        if (rim[i]) {
            if (rim[i] != 2)
                throw std::runtime_error("Nonmanifold open boundary");
            open += root(i) == int(i);
        }
    if (components != 1 || open != 1)
        throw std::runtime_error("Expected one connected mesh with a single open rim. Components " +
                                 std::to_string(components) + ", open rims " + std::to_string(open));
    return {{"vertices", mesh.xyz.size()},
            {"triangles", mesh.faces.size()},
            {"components", components},
            {"open_boundary_components", open},
            {"boundary_edges", rim_edges}};
}
} // namespace

void deliver(const BakedSurface &baked, const Captures &views, const fs::path &prepared, const fs::path &web,
             const fs::path &output) {
    if (fs::exists(output) || fs::is_symlink(output))
        throw std::runtime_error("Output already exists");
    fs::create_directories(output.parent_path().empty() ? fs::path(".") : output.parent_path());
    auto pattern = (output.parent_path() / ".atlas-export-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
        throw std::runtime_error("Cannot create model staging folder");
    const fs::path stage(pattern);
    try {
        if (!cv::imwrite((stage / "face_texture.png").string(), baked.texture,
                         {cv::IMWRITE_PNG_COMPRESSION, 3}))
            throw std::runtime_error("Cannot write PNG atlas");
        const auto preview = baked.ownership.size();
        const double scale = std::min(1., 1024. / std::max(preview.width, preview.height));
        cv::Mat labels;
        cv::resize(baked.ownership, labels, {}, scale, scale, cv::INTER_NEAREST);
        cv::Mat sources(labels.size(), CV_8UC3);
        const std::array<cv::Vec3b, 5> palette{
            {{28, 26, 24}, {105, 105, 105}, {225, 151, 75}, {64, 135, 224}, {117, 180, 77}}};
        for (int y = 0; y < labels.rows; ++y)
            for (int x = 0; x < labels.cols; ++x)
                sources.at<cv::Vec3b>(y, x) = palette[labels.at<signed char>(y, x) + 2];
        if (!cv::imwrite((stage / "texture_sources.jpg").string(), sources))
            throw std::runtime_error("Cannot write source map");
        auto quality = mesh_checks(baked.mesh);
        quality["views"] = compare_capture(baked, views, stage / "capture_comparison.png");
        quality["atlas_wh"] = baked.report.at("atlas_wh");
        quality["photographic_projection_fraction"] = baked.report.at("photographic_projection_fraction");
        write_json(stage / "quality.json", quality);
        export_mesh(baked.mesh, baked.normals, stage);
        archive_texture(stage);
        write_json(stage / "texture_report.json", baked.report);
        Json camera;
        const auto refs = read_json(prepared / "reference.json");
        for (int i = 0; i < 3; ++i) {
            const auto &c = views[i];
            camera["views"][names[i]] = {{"frame_size_wh", {c.depth.cols, c.depth.rows}},
                                         {"native_size_wh", {c.photo.cols, c.photo.rows}},
                                         {"intrinsics", matrix(c.intrinsic)},
                                         {"world_to_camera", matrix(c.pose)},
                                         {"frame_from_native", matrix(c.frame)}};
            const auto &ref = refs.at("views").at(names[i]);
            const auto box = ref.at("crop_xywh").get<std::array<int, 4>>();
            const cv::Rect crop(box[0], box[1], box[2], box[3]);
            const auto name = fs::path(ref.at("file").get<std::string>());
            if (name.filename() != name || (crop & cv::Rect(0, 0, c.photo.cols, c.photo.rows)) != crop ||
                crop.empty())
                throw std::runtime_error("Invalid viewer photo crop");
            if (!cv::imwrite((stage / name).string(), c.photo(crop), {cv::IMWRITE_JPEG_QUALITY, 93}))
                throw std::runtime_error("Cannot write viewer photo");
        }
        write_json(stage / "camera.json", camera);
        write_json(stage / "reference.json", refs);
        std::ifstream input(web / "viewer.html");
        if (!input)
            throw std::runtime_error("Cannot read viewer template");
        std::ostringstream content;
        content << input.rdbuf();
        auto html = content.str();
        replace(html, "<html ", "<html data-open-top ");
        const auto id = prepared.filename().string();
        const auto safe = std::all_of(id.begin(), id.end(), [](char c) { return c >= '0' && c <= '9'; });
        replace(html, "9 号头部重建 V5", (safe ? "Beining " + id + " 号 · " : "") + std::string("C++ 连续 UV"));
        replace(html, "head.obj", "face.obj");
        replace(html, "head.mtl", "face.mtl");
        replace(html, "head.png", "face_texture.png");
        replace(html, "head_textured.zip", "face_textured.zip");
        replace(html, "<ul class=\"files\">",
                "<ul class=\"files\"><li><a href=\"./texture_sources.jpg\">纹理来源图</a></li>");
        {
            std::ofstream viewer(stage / "viewer.html");
            viewer.exceptions(std::ios::badbit | std::ios::failbit);
            viewer << html;
        }
        fs::copy(web / "vendor", stage / "vendor", fs::copy_options::recursive);
        fs::rename(stage, output);
    } catch (...) {
        std::error_code error;
        fs::remove_all(stage, error);
        throw;
    }
}
} // namespace face
