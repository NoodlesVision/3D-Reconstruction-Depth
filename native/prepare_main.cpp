#include "surface_data.hpp"
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <iostream>

namespace face {
namespace {
constexpr int semantic_size = 512;
constexpr const char *parser_digest = "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f";

struct ResizeWeights {
    int first;
    std::vector<int> values;
};
std::vector<ResizeWeights> weights(int source, int target, int support) {
    std::vector<ResizeWeights> output;
    const double scale = double(source) / target, stretch = std::max(1., scale);
    const auto filter = [&](double x) {
        x = std::abs(x);
        if (x >= support)
            return 0.;
        if (support == 1)
            return 1 - x;
        if (x == 0)
            return 1.;
        const auto a = CV_PI * x;
        return std::sin(a) * std::sin(a / 3) / (a * a / 3);
    };
    for (int i = 0; i < target; ++i) {
        const double center = (i + .5) * scale;
        const int start = std::max(0, int(center - stretch * support + .5));
        const int end = std::min(source, int(center + stretch * support + .5));
        std::vector<double> kernel;
        double sum = 0;
        for (int x = start; x < end; ++x) {
            kernel.push_back(filter((x + .5 - center) / stretch));
            sum += kernel.back();
        }
        output.push_back({start, {}});
        for (double a : kernel)
            output.back().values.push_back(std::lround(a / sum * (1 << 22)));
    }
    return output;
}

// Pillow downsamples with a widening filter and a rounded 8-bit intermediate.
cv::Mat photo_resize(const cv::Mat &photo, cv::Size size, int support) {
    if (photo.size() == size)
        return photo;
    const auto wx = weights(photo.cols, size.width, support), wy = weights(photo.rows, size.height, support);
    cv::Mat rows(photo.rows, size.width, CV_8UC3), output(size, CV_8UC3);
    constexpr int half = 1 << 21;
    const auto finish = [](const cv::Vec3i &v) {
        return cv::Vec3b(cv::saturate_cast<uchar>(v[0] >> 22), cv::saturate_cast<uchar>(v[1] >> 22),
                         cv::saturate_cast<uchar>(v[2] >> 22));
    };
    cv::parallel_for_(cv::Range(0, photo.rows), [&](const cv::Range &range) {
        for (int y = range.start; y < range.end; ++y)
            for (int x = 0; x < size.width; ++x) {
                cv::Vec3i sum(half, half, half);
                const auto &w = wx[x];
                for (std::size_t i = 0; i < w.values.size(); ++i)
                    sum += w.values[i] * cv::Vec3i(photo.at<cv::Vec3b>(y, w.first + i));
                rows.at<cv::Vec3b>(y, x) = finish(sum);
            }
    });
    cv::parallel_for_(cv::Range(0, size.height), [&](const cv::Range &range) {
        for (int y = range.start; y < range.end; ++y)
            for (int x = 0; x < size.width; ++x) {
                cv::Vec3i sum(half, half, half);
                const auto &w = wy[y];
                for (std::size_t i = 0; i < w.values.size(); ++i)
                    sum += w.values[i] * cv::Vec3i(rows.at<cv::Vec3b>(w.first + i, x));
                output.at<cv::Vec3b>(y, x) = finish(sum);
            }
    });
    return output;
}

cv::Rect2d face_box(cv::dnn::Net &net, const cv::Mat &thumbnail) {
    net.setInput(cv::dnn::blobFromImage(thumbnail, 1, {}, cv::Scalar(104, 117, 123)));
    std::vector<std::string> names;
    for (int i = 0; i < 6; ++i) {
        names.push_back("scores" + std::to_string(i));
        names.push_back("offsets" + std::to_string(i));
    }
    std::vector<cv::Mat> output;
    net.forward(output, names);
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    for (int i = 0; i < 6; ++i) {
        const int stride = 4 << i;
        const auto &cls = output[2 * i];
        const auto &reg = output[2 * i + 1];
        if (cls.dims != 4 || cls.size[1] != 2 || reg.dims != 4 || reg.size[1] != 4)
            throw std::runtime_error("Invalid S3FD layer shapes");
        const int w = cls.size[3], h = cls.size[2], plane = w * h;
        const auto *c = cls.ptr<float>();
        const auto *r = reg.ptr<float>();
        for (int j = 0; j < plane; ++j) {
            const double score = 1 / (1 + std::exp(double(c[j] - c[j + plane])));
            if (score <= .5)
                continue;
            const double anchor = 4 * stride;
            const double x = stride * (j % w + .5) + .1 * anchor * r[j],
                         y = stride * (j / w + .5) + .1 * anchor * r[j + plane];
            const double a = anchor * std::exp(.2 * r[j + 2 * plane]),
                         b = anchor * std::exp(.2 * r[j + 3 * plane]);
            boxes.emplace_back(x - a / 2, y - b / 2, a, b);
            scores.push_back(score);
        }
    }
    std::vector<int> chosen;
    cv::dnn::NMSBoxes(boxes, scores, .5f, .3f, chosen);
    if (chosen.size() != 1)
        throw std::runtime_error("Expected one face in the source image");
    return boxes[chosen[0]];
}

std::vector<cv::Point2d> keypoints(cv::dnn::Net &detector, cv::dnn::Net &fan, const cv::Mat &source) {
    const auto max_side = std::max(source.rows, source.cols);
    const auto ratio = std::min(1., 680. / max_side);
    const auto reduced = photo_resize(
        source, {std::max(1, cvRound(ratio * source.cols)), std::max(1, cvRound(ratio * source.rows))}, 3);
    const auto box = face_box(detector, reduced);
    const double side = (box.width + box.height) * 200 / 195;
    const cv::Point2d center(box.x + .50 * box.width, box.y + .38 * box.height);
    const cv::Point lo(int(center.x - side / 2 + side / 256), int(center.y - side / 2 + side / 256));
    const cv::Point hi(int(center.x + side / 2), int(center.y + side / 2));
    const cv::Rect crop(lo, hi), inside = crop & cv::Rect({}, reduced.size());
    if (crop.empty() || inside.empty())
        throw std::runtime_error("Invalid FAN landmark crop");
    cv::Mat patch(crop.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    reduced(inside).copyTo(patch(cv::Rect(inside.tl() - lo, inside.size())));
    cv::resize(patch, patch, {256, 256}, 0, 0, cv::INTER_LINEAR);
    fan.setInput(cv::dnn::blobFromImage(patch, 1. / 255, {}, {}, true));
    const auto heat = fan.forward("heatmaps");
    if (heat.total() != 68 * 64 * 64)
        throw std::runtime_error("Invalid FAN heatmap shapes");
    std::vector<cv::Point2d> result;
    const auto *values = heat.ptr<float>();
    const auto sign = [](float n) { return (n > 0) - (n < 0); };
    for (int i = 0; i < 68; ++i) {
        const auto *map = values + i * 64 * 64;
        const int peak = std::max_element(map, map + 64 * 64) - map, x = peak % 64, y = peak / 64;
        const bool local = x > 0 && y > 0 && x < 63 && y < 63;
        const double u = x + .5 + (local ? .25 * sign(map[peak + 1] - map[peak - 1]) : 0);
        const double v = y + .5 + (local ? .25 * sign(map[peak + 64] - map[peak - 64]) : 0);
        const int xx = int(center.x + (u / 64 - .5) * side), yy = int(center.y + (v / 64 - .5) * side);
        result.emplace_back((xx + .5) * semantic_size / reduced.cols - .5,
                            (yy + .5) * semantic_size / reduced.rows - .5);
    }
    return result;
}

std::vector<cv::Point> outline(const cv::Mat &mask, double tolerance) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        throw std::runtime_error("Head outline is empty");
    const auto candidate = std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
        return cv::contourArea(a) < cv::contourArea(b);
    });
    std::vector<cv::Point> result;
    cv::approxPolyDP(*candidate, result, tolerance, true);
    return result;
}

cv::Mat head_component(const cv::Mat &binary, const std::vector<cv::Point2d> &landmarks) {
    cv::Mat smooth, labels;
    cv::morphologyEx(binary, smooth, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
    const auto n = cv::connectedComponents(smooth, labels);
    if (n < 2)
        throw std::runtime_error("Head semantic region is empty");
    std::vector<int> count(n);
    for (int i = 17; i < 68; ++i) {
        const auto p = landmarks[i];
        ++count[labels.at<int>(std::clamp(cvRound(p.y), 0, 511), std::clamp(cvRound(p.x), 0, 511))];
    }
    const auto best = std::max_element(count.begin() + 1, count.end());
    if (*best < .65 * 51)
        throw std::runtime_error("Segmented head does not contain the facial landmarks");
    return labels == std::distance(count.begin(), best);
}

cv::Mat head_envelope(const std::vector<cv::Point> &poly) {
    cv::Mat mask(512, 512, CV_8U, cv::Scalar(0)), hull = mask.clone();
    std::vector<cv::Point> convex;
    cv::convexHull(poly, convex);
    cv::fillConvexPoly(hull, convex, 255);
    cv::fillPoly(mask, std::vector{poly}, 255);
    const auto bounds = cv::boundingRect(poly);
    for (int x = 0; x < mask.cols; ++x) {
        int start = 0;
        while (start < mask.rows && !mask.at<uchar>(start, x))
            ++start;
        if (start <= bounds.y + .37 * (bounds.height - 1))
            for (int y = 0; y < start; ++y)
                mask.at<uchar>(y, x) |= hull.at<uchar>(y, x);
    }
    return mask;
}

Json to_json(const std::vector<cv::Point> &p) {
    Json points = Json::array();
    for (auto x : p)
        points.push_back({x.x, x.y});
    return points;
}

void prepare(const std::array<fs::path, 3> &files, const fs::path &dest, const fs::path &parser_path,
             const fs::path &detector_path, const fs::path &fan_path, const Json &review) {
    if (fs::exists(dest) || fs::is_symlink(dest))
        throw std::runtime_error("Choose a new prepared output directory");
    if (sha256(parser_path) != parser_digest)
        throw std::runtime_error("Expected the pinned BiSeNet parser");
    auto parser = cv::dnn::readNetFromONNX(parser_path.string());
    auto detector = cv::dnn::readNetFromONNX(detector_path.string());
    auto fan = cv::dnn::readNetFromONNX(fan_path.string());
    fs::create_directories(dest.parent_path().empty() ? fs::path(".") : dest.parent_path());
    auto pattern = (dest.parent_path() / ".prepare-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
        throw std::runtime_error("Cannot create preparation directory");
    const fs::path stage(pattern);
    try {
        fs::create_directory(stage / "photos");
        Json rois{{"reference_width", 512}, {"reference_height", 512}}, sources, reference, masks;
        cv::Size common;
        for (int i = 0; i < 3; ++i) {
            const auto file = fs::canonical(files[i]);
            const std::string view = names[i];
            const auto hash = sha256(file);
            auto photo = cv::imread(file.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
            if (photo.empty())
                throw std::runtime_error("Cannot decode source photo");
            if (i == 0)
                common = photo.size();
            if (common != photo.size())
                throw std::runtime_error("Source photos have different dimensions");
            fs::create_symlink(file, stage / "photos" / (view + "_img_cross.jpg"));
            const auto points = keypoints(detector, fan, photo);
            const auto small = photo_resize(photo, {512, 512}, 1);
            auto blob = cv::dnn::blobFromImage(small, 1. / 255, {}, {}, true);
            const float mean[]{.485f, .456f, .406f}, dev[]{.229f, .224f, .225f};
            for (int channel = 0; channel < 3; ++channel)
                for (int j = 0; j < 512 * 512; ++j) {
                    auto &a = blob.ptr<float>()[channel * 512 * 512 + j];
                    a = (a - mean[channel]) / dev[channel];
                }
            parser.setInput(blob);
            const auto scores = parser.forward("output");
            if (scores.total() != 19 * 512 * 512)
                throw std::runtime_error("Invalid BiSeNet labels");
            cv::Mat face(512, 512, CV_8U), hair(512, 512, CV_8U), ears(512, 512, CV_8U);
            for (int j = 0; j < 512 * 512; ++j) {
                const auto *p = scores.ptr<float>() + j;
                int k = 0;
                for (int a = 1; a < 19; ++a)
                    if (p[a * 512 * 512] > p[k * 512 * 512])
                        k = a;
                face.data[j] = k >= 1 && k <= 13 && k != 9 ? 255 : 0;
                hair.data[j] = k == 17 ? 255 : 0;
                ears.data[j] = k == 7 || k == 8 ? 255 : 0;
            }
            cv::Mat head = face | hair;
            const auto range =
                std::minmax_element(points.begin(), points.end(), [](auto a, auto b) { return a.y < b.y; });
            const int bottom = std::clamp(int(points[8].y + .065 * (range.second->y - range.first->y)), 0, 512);
            head.rowRange(bottom, 512).setTo(0);
            if (!review.empty()) {
                const auto &record = review.at("views").at(view);
                if (record.at("sha256") != hash)
                    throw std::runtime_error("Outline review does not match photo " + view);
                std::vector<cv::Point> fixed;
                for (const auto &p : record.at("polygon_260x330")) {
                    const double x = (p[0].get<double>() + .5) * 512 / 260 - .5,
                                 y = (p[1].get<double>() + .5) * 512 / 330 - .5;
                    fixed.emplace_back(cvRound(x * 16), cvRound(y * 16));
                    rois["capture_limits"][view].push_back({x, y});
                }
                cv::Mat mask = cv::Mat::zeros(head.size(), CV_8U);
                cv::fillPoly(mask, std::vector{fixed}, 255, cv::LINE_8, 4);
                head &= mask;
            }
            const auto support = head_component(head, points);
            const auto poly = outline(support, 1.1);
            if (poly.size() < 10 || cv::countNonZero(support) < .035 * support.total())
                throw std::runtime_error("Implausible head outline");
            rois["polygons"][view] = to_json(poly);
            rois["depth_polygons"][view] = to_json(outline(head_envelope(poly), .7));
            rois["photo_sha256"][view] = hash;
            hair &= support;
            ears &= support;
            const auto save = [&](std::string prefix, const cv::Mat &im) {
                const auto path = stage / (prefix + view + ".png");
                if (!cv::imwrite(path.string(), im))
                    throw std::runtime_error("Cannot write head mask");
                return path;
            };
            save("mask_", support);
            const auto hair_path = save("hair_", hair);
            save("ears_", ears);
            const auto face_path = save("face_mask_", face);
            masks["views"][view] = {{"photo_sha256", hash}, {"mask_sha256", sha256(face_path)}};
            auto &src = sources["views"][view];
            src = {{"sha256", hash},
                   {"source", file.filename().string()},
                   {"native_wh", {common.width, common.height}},
                   {"hair_mask_sha256", sha256(hair_path)}};
            for (auto p : points)
                src["landmarks68_native"].push_back(
                    {(p.x + .5) * common.width / 512 - .5, (p.y + .5) * common.height / 512 - .5});
            const auto b = cv::boundingRect(poly);
            const auto x0 = std::max(0, int(std::floor((b.x - 9) * common.width / 512.))),
                       y0 = std::max(0, int(std::floor((b.y - 9) * common.height / 512.)));
            const auto x1 = std::min(common.width, int(std::ceil((b.br().x + 9) * common.width / 512.))),
                       y1 = std::min(common.height, int(std::ceil((b.br().y + 9) * common.height / 512.)));
            reference["views"][view] = {{"file", "reference_" + view + ".jpg"},
                                        {"crop_xywh", {x0, y0, x1 - x0, y1 - y0}}};
        }
        sources["parser_sha256"] = masks["parser_sha256"] = parser_digest;
        write_json(stage / "head_rois.json", rois);
        write_json(stage / "sources.json", sources);
        write_json(stage / "face_masks.json", masks);
        write_json(stage / "reference.json", reference);
        fs::rename(stage, dest);
    } catch (...) {
        std::error_code err;
        fs::remove_all(stage, err);
        throw;
    }
}
} // namespace
} // namespace face

int main(int argc, char **argv) {
    if (argc != 8 && argc != 10) {
        std::cerr << "Usage: head-prepare parser.onnx s3fd.onnx fan68.onnx output-dir F.jpg L.jpg R.jpg "
                     "[outline-review.json case-id]\n";
        return 2;
    }
    try {
        cv::setNumThreads(8);
        const auto reviewed =
            argc == 10 ? face::read_json(argv[8]).value(argv[9], face::Json::object()) : face::Json::object();
        face::prepare({argv[5], argv[6], argv[7]}, argv[4], argv[1], argv[2], argv[3], reviewed);
        std::cout << argv[4] << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
