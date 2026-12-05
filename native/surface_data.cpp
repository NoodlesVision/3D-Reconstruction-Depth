#include "surface_data.hpp"

#include <archive.h>
#include <archive_entry.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <openssl/evp.h>

#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace face {
namespace {

cv::Mat decode_npy(const std::vector<char> &bytes) {
    if (bytes.size() < 10 || std::memcmp(bytes.data(), "\x93NUMPY", 6) || bytes[6] != 1)
        throw std::runtime_error("Expected NPY v1 array");
    const auto length = 10 + std::uint8_t(bytes[8]) + 256 * std::uint8_t(bytes[9]);
    if (std::size_t(length) > bytes.size())
        throw std::runtime_error("Truncated NPY header");
    const std::string header(bytes.data() + 10, bytes.data() + length);
    if (header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error("Expected row-major array");
    const auto type = header.find("'descr': '");
    const auto open = header.find('('), close = header.find(')');
    if (type == std::string::npos || open == std::string::npos || close < open)
        throw std::runtime_error("Invalid NPY header");
    const auto dtype = header.substr(type + 10, 3);
    int kind;
    if (dtype == "<f4")
        kind = CV_32F;
    else if (dtype == "<f8")
        kind = CV_64F;
    else if (dtype == "<i4")
        kind = CV_32S;
    else if (dtype == "|b1" || dtype == "|u1")
        kind = CV_8U;
    else if (dtype == "<i8")
        return {};
    else
        throw std::runtime_error("Unsupported NPY dtype " + dtype);
    auto axes = header.substr(open + 1, close - open - 1);
    std::replace(axes.begin(), axes.end(), ',', ' ');
    std::istringstream shape(axes);
    std::vector<int> sizes;
    for (int d; shape >> d;)
        sizes.push_back(d);
    if (sizes.empty())
        sizes = {1, 1};
    if (sizes.size() == 1)
        sizes.push_back(1);
    if (sizes.size() > 2)
        return {};
    const auto available = bytes.size() - length;
    if (sizes[0] < 1 || sizes[1] < 1 || std::size_t(sizes[0]) * sizes[1] * CV_ELEM_SIZE(kind) != available)
        throw std::runtime_error("Invalid NPY payload size");
    cv::Mat out(sizes[0], sizes[1], kind);
    std::memcpy(out.data, bytes.data() + length, available);
    return out;
}

std::map<std::string, cv::Mat> npz(const fs::path &path) {
    std::unique_ptr<archive, decltype(&archive_read_free)> reader(archive_read_new(), archive_read_free);
    if (!reader || archive_read_support_format_zip(reader.get()) != ARCHIVE_OK ||
        archive_read_open_filename(reader.get(), path.c_str(), 1 << 16) != ARCHIVE_OK)
        throw std::runtime_error("Cannot open NPZ " + path.string());
    std::map<std::string, cv::Mat> result;
    archive_entry *entry{};
    int status;
    while ((status = archive_read_next_header(reader.get(), &entry)) == ARCHIVE_OK) {
        const fs::path name(archive_entry_pathname(entry));
        if (name.extension() != ".npy") {
            archive_read_data_skip(reader.get());
            continue;
        }
        const auto size = archive_entry_size(entry);
        if (size < 10 || size > (1 << 27))
            throw std::runtime_error("Invalid NPZ member size");
        std::vector<char> data(size);
        std::size_t offset = 0;
        while (offset < data.size()) {
            const auto amount = archive_read_data(reader.get(), data.data() + offset, data.size() - offset);
            if (amount <= 0)
                throw std::runtime_error("Truncated NPZ member");
            offset += amount;
        }
        if (!result.emplace(name.stem().string(), decode_npy(data)).second)
            throw std::runtime_error("Duplicate NPZ member");
    }
    if (status != ARCHIVE_EOF)
        throw std::runtime_error("Invalid NPZ archive " + path.string());
    return result;
}

template <int N> cv::Matx<double, N, N> read_matrix(const cv::Mat &mat) {
    if (mat.rows != N || mat.cols != N)
        throw std::runtime_error("Unexpected camera matrix dimensions");
    cv::Matx<double, N, N> value;
    cv::Mat header(N, N, CV_64F, value.val);
    mat.convertTo(header, CV_64F);
    if (!cv::checkRange(header))
        throw std::runtime_error("Invalid camera matrix");
    return value;
}

cv::Mat projected_mask(const Json &vertices, cv::Size reference, const Capture &view, int shift = 4) {
    std::vector<cv::Point> contour;
    for (const auto &p : vertices) {
        const double x = (p[0].get<double>() + .5) * view.photo.cols / reference.width - .5;
        const double y = (p[1].get<double>() + .5) * view.photo.rows / reference.height - .5;
        const auto q = pixel(view.frame, {x, y, 1});
        contour.emplace_back(cvRound((1 << shift) * q.x), cvRound((1 << shift) * q.y));
    }
    if (contour.size() < 3)
        throw std::runtime_error("Invalid outline polygon");
    cv::Mat mask(view.depth.size(), CV_8U, cv::Scalar(0));
    cv::fillPoly(mask, std::vector{contour}, cv::Scalar(1), cv::LINE_8, shift);
    return mask;
}

cv::Mat resize_mask(const fs::path &src, const Capture &view, bool mapped) {
    const auto image = cv::imread(src.string(), cv::IMREAD_GRAYSCALE);
    if (image.empty())
        throw std::runtime_error("Cannot read " + src.string());
    cv::Mat mask;
    if (mapped) {
        const double sx = double(view.photo.cols) / image.cols, sy = double(view.photo.rows) / image.rows;
        const cv::Matx33d native(sx, 0, (sx - 1) / 2, 0, sy, (sy - 1) / 2, 0, 0, 1);
        const auto affine = view.frame * native;
        cv::warpAffine(image, mask, cv::Mat(affine).rowRange(0, 2), view.depth.size(), cv::INTER_NEAREST);
    } else
        cv::resize(image, mask, view.depth.size(), 0, 0, cv::INTER_NEAREST);
    return mask > 0;
}
} // namespace

std::string sha256(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("Cannot initialize SHA-256");
    std::vector<char> buffer(256 * 1024);
    while (file.read(buffer.data(), buffer.size()) || file.gcount() > 0)
        if (EVP_DigestUpdate(hash.get(), buffer.data(), file.gcount()) != 1)
            throw std::runtime_error("SHA-256 failed");
    std::array<unsigned char, 32> bin{};
    if (file.bad() || EVP_DigestFinal_ex(hash.get(), bin.data(), nullptr) != 1)
        throw std::runtime_error("Cannot hash " + path.string());
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned x : bin)
        out << std::setw(2) << x;
    return out.str();
}

Json read_json(const fs::path &path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot read " + path.string());
    return Json::parse(in);
}

void write_json(const fs::path &path, const Json &record) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << record.dump(2) << '\n';
}

Mesh load_mesh(const fs::path &path) {
    const auto storage = npz(path);
    cv::Mat points, uv;
    storage.at("vertices").convertTo(points, CV_64F);
    storage.at("uv").convertTo(uv, CV_64F);
    const auto &faces = storage.at("faces");
    if (points.cols != 3 || uv.cols != 2 || uv.rows != points.rows || faces.cols != 3 ||
        faces.type() != CV_32S || !cv::checkRange(points) || !cv::checkRange(uv))
        throw std::runtime_error("Expected a single-chart triangular mesh");
    Mesh mesh;
    for (int row = 0; row < points.rows; ++row) {
        const auto *p = points.ptr<double>(row);
        const auto *t = uv.ptr<double>(row);
        mesh.xyz.emplace_back(p[0], p[1], p[2]);
        mesh.uv.emplace_back(t[0], t[1]);
    }
    for (int row = 0; row < faces.rows; ++row) {
        const auto *f = faces.ptr<int>(row);
        for (int j = 0; j < 3; ++j)
            if (f[j] < 0 || f[j] >= points.rows)
                throw std::runtime_error("Invalid face index");
        mesh.faces.emplace_back(f[0], f[1], f[2]);
    }
    return mesh;
}

Captures load_captures(const fs::path &prepared, const fs::path &dep, const fs::path &jaw) {
    const auto rois = read_json(prepared / "head_rois.json");
    const auto source = read_json(prepared / "sources.json").at("views");
    const auto semantics = read_json(prepared / "face_masks.json").at("views");
    const auto report = read_json(dep / "report.json").at("views");
    const cv::Size reference(rois.at("reference_width"), rois.at("reference_height"));
    const auto extended = jaw.empty() ? std::map<std::string, cv::Mat>{} : npz(jaw);
    Captures captures;
    for (int i = 0; i < 3; ++i) {
        const std::string view = names[i];
        auto &c = captures[i];
        const auto path = prepared / "photos" / (view + "_img_cross.jpg");
        const auto hash = sha256(path);
        if (hash != source.at(view).at("sha256") || hash != rois.at("photo_sha256").at(view) ||
            hash != report.at(view).at("source_sha256"))
            throw std::runtime_error("Photos, mask and depth disagree on " + view);
        c.photo = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (c.photo.empty())
            throw std::runtime_error("Cannot decode " + path.string());
        const auto data = npz(dep / (view + ".npz"));
        c.depth = data.at("depth");
        c.confidence = data.at("confidence");
        c.valid = data.at("valid");
        if (c.depth.type() != CV_32F || c.confidence.type() != CV_32F || c.valid.type() != CV_8U ||
            c.depth.size() != c.confidence.size() || c.depth.size() != c.valid.size())
            throw std::runtime_error("Invalid depth frame");
        c.pose = read_matrix<4>(data.at("world_to_camera"));
        c.intrinsic = read_matrix<3>(data.at("intrinsics"));
        c.frame = read_matrix<3>(data.at("native_to_frame"));
        c.mask = projected_mask(rois.at("polygons").at(view), reference, c);
        c.grid_mask = projected_mask(rois.at("polygons").at(view), reference, c, 0);
        if (auto found = extended.find(view); found != extended.end()) {
            if (found->second.size() != c.mask.size())
                throw std::runtime_error("Mismatched jaw evidence frame");
            c.mask |= found->second;
        }
        if (rois.contains("depth_polygons") && rois.at("depth_polygons").contains(view))
            c.envelope = projected_mask(rois.at("depth_polygons").at(view), reference, c, 0);
        if (rois.contains("capture_limits") && rois.at("capture_limits").contains(view))
            c.limit = projected_mask(rois.at("capture_limits").at(view), reference, c, 0);
        for (const auto &point : source.at(view).at("landmarks68_native"))
            c.landmarks.emplace_back(point[0].get<double>(), point[1].get<double>());
        const auto face_path = prepared / ("face_mask_" + view + ".png");
        const auto hair_path = prepared / ("hair_" + view + ".png");
        const auto ear_path = prepared / ("ears_" + view + ".png");
        if (semantics.at(view).at("photo_sha256") != hash ||
            semantics.at(view).at("mask_sha256") != sha256(face_path) ||
            source.at(view).at("hair_mask_sha256") != sha256(hair_path))
            throw std::runtime_error("Semantic masks do not match the source photograph for " + view);
        c.face = resize_mask(face_path, c, true);
        c.hair = resize_mask(hair_path, c, true);
        c.ear = resize_mask(ear_path, c, false);
    }
    return captures;
}

void export_mesh(const Mesh &mesh, const std::vector<cv::Vec3f> &normals, const fs::path &output) {
    std::ofstream obj(output / "face.obj"), mtl(output / "face.mtl");
    obj.exceptions(std::ios::badbit | std::ios::failbit);
    mtl.exceptions(std::ios::badbit | std::ios::failbit);
    obj << "mtllib face.mtl\n" << std::setprecision(17);
    for (const auto &p : mesh.xyz)
        obj << "v " << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
    for (const auto &p : mesh.uv)
        obj << "vt " << p.x << ' ' << p.y << '\n';
    for (const auto &n : normals)
        obj << "vn " << n[0] << ' ' << n[1] << ' ' << n[2] << '\n';
    obj << "usemtl photographs\ns 1\n";
    for (const auto &f : mesh.faces) {
        obj << "f";
        for (int j = 0; j < 3; ++j) {
            const int index = f[j] + 1;
            obj << ' ' << index << '/' << index << '/' << index;
        }
        obj << '\n';
    }
    mtl << "newmtl photographs\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd face_texture.png\n";
}

void archive_texture(const fs::path &directory) {
    std::unique_ptr<archive, decltype(&archive_write_free)> out(archive_write_new(), archive_write_free);
    const auto check = [&](int value) {
        if (value != ARCHIVE_OK)
            throw std::runtime_error(archive_error_string(out.get()));
    };
    if (!out)
        throw std::runtime_error("Cannot allocate ZIP writer");
    check(archive_write_set_format_zip(out.get()));
    check(archive_write_open_filename(out.get(), (directory / "face_textured.zip").c_str()));
    for (const char *name : {"face.obj", "face.mtl", "face_texture.png"}) {
        const auto path = directory / name;
        std::ifstream file(path, std::ios::binary);
        std::unique_ptr<archive_entry, decltype(&archive_entry_free)> entry(archive_entry_new(),
                                                                            archive_entry_free);
        if (!file || !entry)
            throw std::runtime_error("Cannot package " + path.string());
        archive_entry_set_pathname(entry.get(), name);
        archive_entry_set_size(entry.get(), fs::file_size(path));
        archive_entry_set_filetype(entry.get(), AE_IFREG);
        archive_entry_set_perm(entry.get(), 0644);
        check(archive_write_header(out.get(), entry.get()));
        std::array<char, 65536> data;
        while (file.read(data.data(), data.size()) || file.gcount() > 0)
            if (archive_write_data(out.get(), data.data(), file.gcount()) != file.gcount())
                throw std::runtime_error("ZIP write failed");
        if (file.bad())
            throw std::runtime_error("Cannot read " + path.string());
        check(archive_write_finish_entry(out.get()));
    }
    check(archive_write_close(out.get()));
}
} // namespace face
