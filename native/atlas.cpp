#include "atlas.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>

#include <cmath>
#include <limits>
#include <numeric>

namespace face {
namespace {
constexpr double strict_depth = .040, relaxed_depth = .105, eligible_ratio = .65;
constexpr int gutter = 14;
constexpr char invisible = -2, unobserved = -1;

struct Raster {
    cv::Mat triangle, barycentric, depth;
    std::size_t overlap = 0;
    Raster(cv::Size wh, bool with_depth) : triangle(wh, CV_32S, cv::Scalar(-1)), barycentric(wh, CV_32FC2) {
        if (with_depth)
            depth = cv::Mat(wh, CV_32F, cv::Scalar(std::numeric_limits<float>::infinity()));
    }
};
Raster draw_triangles(const std::vector<cv::Point2f> &xy, const Mesh &mesh, cv::Size size,
                      const std::vector<float> &z = {}, bool front_only = false) {
    Raster r(size, !z.empty());
    for (std::size_t i = 0; i < mesh.faces.size(); ++i) {
        const auto f = mesh.faces[i];
        if (!z.empty() && std::min({z[f[0]], z[f[1]], z[f[2]]}) <= 1e-5)
            continue;
        const auto a = xy[f[0]], b = xy[f[1]], c = xy[f[2]];
        const auto s = b - c, t = a - c;
        const float det = s.y * t.x - s.x * t.y;
        if (std::abs(det) < 1e-8 || !std::isfinite(det) || (front_only && det >= 0))
            continue;
        const int x0 = std::max(0, int(std::ceil(std::min({a.x, b.x, c.x}))));
        const int x1 = std::min(size.width - 1, int(std::floor(std::max({a.x, b.x, c.x}))));
        const int y0 = std::max(0, int(std::ceil(std::min({a.y, b.y, c.y}))));
        const int y1 = std::min(size.height - 1, int(std::floor(std::max({a.y, b.y, c.y}))));
        for (int y = y0; y <= y1; ++y) {
            auto *ids = r.triangle.ptr<int>(y);
            auto *weights = r.barycentric.ptr<cv::Vec2f>(y);
            auto *depths = r.depth.empty() ? nullptr : r.depth.ptr<float>(y);
            const auto dy = double(y) - c.y;
            for (int x = x0; x <= x1; ++x) {
                const auto dx = double(x) - c.x;
                double u = (s.y * dx - s.x * dy) / det;
                double v = (t.x * dy - t.y * dx) / det;
                const double w = 1 - u - v;
                if (std::min({u, v, w}) < -1e-6)
                    continue;
                if (depths) {
                    const double current = 1 / (u / z[f[0]] + v / z[f[1]] + w / z[f[2]]);
                    if (current >= depths[x])
                        continue;
                    depths[x] = current;
                    u *= current / z[f[0]];
                    v *= current / z[f[1]];
                } else if (ids[x] >= 0) {
                    const auto p = weights[x];
                    r.overlap += std::min({u, v, w, double(p[0]), double(p[1]), 1. - p[0] - p[1]}) > .001;
                    continue;
                }
                ids[x] = i;
                weights[x] = cv::Vec2f(u, v);
            }
        }
    }
    return r;
}

std::vector<cv::Point2f> uv_pixels(const Mesh &mesh, cv::Size wh) {
    std::vector<cv::Point2f> pixels;
    pixels.reserve(mesh.uv.size());
    for (auto p : mesh.uv)
        pixels.emplace_back(p.x * wh.width - .5, (1 - p.y) * wh.height - .5);
    return pixels;
}

std::vector<cv::Vec3f> vertex_normals(const Mesh &mesh) {
    std::vector<cv::Vec3f> output(mesh.xyz.size());
    std::vector<cv::Vec3f> local;
    for (auto f : mesh.faces) {
        const auto a = cv::Vec3f(mesh.xyz[f[0]]), b = cv::Vec3f(mesh.xyz[f[1]]), c = cv::Vec3f(mesh.xyz[f[2]]);
        local.push_back((b - a).cross(c - a));
    }
    for (int axis = 0; axis < 3; ++axis)
        for (std::size_t i = 0; i < mesh.faces.size(); ++i)
            output[mesh.faces[i][axis]] += local[i];
    for (auto &n : output)
        n /= std::max(1e-8, cv::norm(n));
    return output;
}

struct SurfacePoint {
    cv::Vec3d point, normal;
};
SurfacePoint point_at(const Mesh &mesh, const std::vector<cv::Vec3f> &normals, int id, cv::Vec2f weights) {
    const auto f = mesh.faces[id];
    const double a = weights[0], b = weights[1], c = 1 - a - b;
    const auto n = a * cv::Vec3d(normals[f[0]]) + b * cv::Vec3d(normals[f[1]]) + c * cv::Vec3d(normals[f[2]]);
    return {a * mesh.xyz[f[0]] + b * mesh.xyz[f[1]] + c * mesh.xyz[f[2]], n / std::max(cv::norm(n), 1e-8)};
}

template <typename T> T lerp_at(const cv::Mat &image, cv::Point2d p) {
    const double x = std::clamp(p.x, 0., image.cols - 1.), y = std::clamp(p.y, 0., image.rows - 1.);
    const int a = int(x), b = int(y);
    const int r = std::min(a + 1, image.cols - 1), d = std::min(b + 1, image.rows - 1);
    const auto *top = image.ptr<T>(b);
    const auto *bottom = image.ptr<T>(d);
    return T((1 - (y - b)) * ((1 - (x - a)) * top[a] + (x - a) * top[r]) +
             (y - b) * ((1 - (x - a)) * bottom[a] + (x - a) * bottom[r]));
}
cv::Vec3f rgb(const cv::Mat &image, cv::Point2d p) {
    const double x = std::clamp(p.x, 0., image.cols - 1.), y = std::clamp(p.y, 0., image.rows - 1.);
    const int a = int(x), b = int(y);
    const int r = std::min(a + 1, image.cols - 1), d = std::min(b + 1, image.rows - 1);
    const auto *top = image.ptr<cv::Vec3b>(b);
    const auto *bottom = image.ptr<cv::Vec3b>(d);
    return (1 - (y - b)) * ((1 - (x - a)) * cv::Vec3f(top[a]) + (x - a) * cv::Vec3f(top[r])) +
           (y - b) * ((1 - (x - a)) * cv::Vec3f(bottom[a]) + (x - a) * cv::Vec3f(bottom[r]));
}

struct Camera {
    const Capture &c;
    cv::Mat low, confidence, distance, coverage, recovery;
    cv::Matx33d native;
    cv::Matx33d rotation;
    cv::Vec3d origin;
    Raster raster;
    Camera(const Capture &capture, const Mesh &mesh)
        : c(capture), native(c.frame.inv()), raster(project_to_capture(mesh)) {
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                rotation(row, col) = c.pose(row, col);
        origin = -(rotation.t() * cv::Vec3d(c.pose(0, 3), c.pose(1, 3), c.pose(2, 3)));
        cv::blur(c.photo, low, {49, 49}, {-1, -1}, cv::BORDER_REFLECT_101);
        cv::distanceTransform(c.mask, distance, cv::DIST_L2, 5);
        std::vector<float> samples;
        for (int y = 0; y < c.depth.rows; ++y)
            for (int x = 0; x < c.depth.cols; ++x)
                if (c.mask.at<uchar>(y, x) && c.valid.at<uchar>(y, x))
                    samples.push_back(c.confidence.at<float>(y, x));
        if (samples.empty())
            throw std::runtime_error("No valid depth inside the photo head outline");
        std::sort(samples.begin(), samples.end());
        const auto quantile = [&](double t) {
            const double p = t * (samples.size() - 1);
            const auto i = std::size_t(p);
            return samples[i] + (p - i) * (samples[std::min(i + 1, samples.size() - 1)] - samples[i]);
        };
        const auto a = quantile(.10), b = quantile(.90);
        const cv::Mat scaled = (c.confidence - a) / std::max(b - a, 1e-6);
        const cv::Mat bounded = cv::min(scaled, 1.);
        confidence = cv::max(bounded, 0.);
        confidence.setTo(0, c.valid == 0);
        const int margin = std::max(2, cvRound(.003 * c.depth.rows));
        const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * margin + 1, 2 * margin + 1});
        cv::Mat interior, near, far;
        cv::erode(c.face, interior, kernel, {-1, -1}, 1, cv::BORDER_CONSTANT, 0);
        cv::Mat z = cv::Mat::zeros(c.depth.size(), CV_32F);
        c.depth.copyTo(z, c.valid);
        cv::erode(z, near, kernel);
        cv::dilate(z, far, kernel);
        const cv::Mat delta = far - near;
        recovery = interior & (distance >= margin) & (near > 0) & (delta <= .028 * near) & (confidence >= .10);
    }

  private:
    Raster project_to_capture(const Mesh &mesh) const {
        std::vector<cv::Point2f> xy;
        std::vector<float> z;
        xy.reserve(mesh.xyz.size());
        z.reserve(mesh.xyz.size());
        for (auto p : mesh.xyz) {
            const auto local = camera_point(c.pose, cv::Vec3f(p));
            xy.emplace_back(pixel(c.intrinsic, local));
            z.push_back(local[2]);
        }
        return draw_triangles(xy, mesh, c.depth.size(), z);
    }
};

struct Sample {
    cv::Point2d frame, photo;
    double quality = 0;
    bool strict = false;
};
Sample sample(const Camera &cam, const SurfacePoint &surface, bool front, bool recovery = false,
              bool for_density = false) {
    const auto p = camera_point(cam.c.pose, surface.point);
    if (p[2] <= 0)
        return {};
    const auto xy = pixel(cam.c.intrinsic, p);
    const auto size = cam.c.depth.size();
    if (xy.x < -.5 || xy.y < -.5 || xy.x >= size.width - .5 || xy.y >= size.height - .5)
        return {};
    const auto orig = pixel(cam.native, {xy.x, xy.y, 1});
    if (orig.x < -.5 || orig.y < -.5 || orig.x >= cam.c.photo.cols - .5 || orig.y >= cam.c.photo.rows - .5)
        return {};
    const int x = std::clamp(cvRound(xy.x), 0, size.width - 1),
              y = std::clamp(cvRound(xy.y), 0, size.height - 1);
    if (!cam.c.valid.at<uchar>(y, x))
        return {};
    const double d = cam.c.depth.at<float>(y, x), mesh_z = cam.raster.depth.at<float>(y, x);
    if (d <= 0)
        return {};
    const double signed_error = (p[2] - d) / d, residual = std::abs(signed_error);
    const double visible_range = std::max(.008 * p[2], .001);
    const auto ray = cam.origin - surface.point;
    const double cosine = ray.dot(surface.normal) / std::max(1e-8, cv::norm(ray));
    const double edge = cam.distance.at<float>(y, x);
    if (recovery) {
        if (!cam.recovery.at<uchar>(y, x) || cosine < .20 || signed_error <= strict_depth ||
            signed_error > relaxed_depth || std::abs(p[2] - mesh_z) > visible_range)
            return {};
    } else if (cosine <= .035 || edge <= 0 || signed_error > strict_depth || residual > relaxed_depth ||
               p[2] > mesh_z + visible_range)
        return {};
    double quality = std::pow(cosine, 1.8) * (.45 + .55 * cam.confidence.at<float>(y, x)) *
                     std::exp(-residual / strict_depth);
    if (!for_density && !recovery)
        quality *= .20 + .80 * std::min(1., edge / 3);
    if (front && !recovery)
        quality *= 1 + 3 * fade(.28, .65, cosine) * (1 - fade(.007, .028, residual));
    return {xy, orig, quality, residual <= strict_depth};
}

std::array<Sample, 3> rank(const std::array<Camera, 3> &cams, const SurfacePoint &p, bool strict_first,
                           bool density = false) {
    std::array<Sample, 3> s;
    for (int i = 0; i < 3; ++i)
        s[i] = sample(cams[i], p, i == 0, false, density);
    if (strict_first && std::any_of(s.begin(), s.end(), [](auto a) { return a.strict; }))
        for (auto &a : s)
            if (!a.strict)
                a.quality = 0;
    return s;
}
int select(const std::array<Sample, 3> &s) {
    int chosen = -1;
    for (int i = 0; i < 3; ++i)
        if (s[i].quality > 0 && (chosen < 0 || s[i].quality > s[chosen].quality))
            chosen = i;
    return chosen;
}

cv::Size native_layout(const Mesh &mesh, const std::array<Camera, 3> &cams) {
    struct Jacobian {
        double uu, vv, uv, area;
    };
    std::vector<Jacobian> derivatives;
    derivatives.reserve(mesh.faces.size());
    for (const auto &f : mesh.faces) {
        const auto a = mesh.xyz[f[0]], b = mesh.xyz[f[1]], c = mesh.xyz[f[2]];
        const auto dp = b - a, dq = c - a;
        const auto s = mesh.uv[f[1]] - mesh.uv[f[0]], t = mesh.uv[f[2]] - mesh.uv[f[0]];
        const auto normal = dp.cross(dq);
        const double det = s.cross(t), norm = cv::norm(normal);
        if (std::abs(det) <= 1e-13 || norm <= 1e-12)
            continue;
        const SurfacePoint mid{(a + b + c) / 3, normal / norm};
        const auto samples = rank(cams, mid, true, true);
        const int owner = select(samples);
        if (owner < 0)
            continue;
        const auto &cam = cams[owner];
        const auto u = cam.rotation * ((dp * t.y - dq * s.y) / det),
                   v = cam.rotation * ((dq * s.x - dp * t.x) / det);
        const auto center = camera_point(cam.c.pose, mid.point);
        const auto fxy = samples[owner].frame;
        const auto project_column = [&](cv::Vec3d column) {
            const auto p = cam.c.intrinsic * column;
            const auto q = cam.native * cv::Vec3d(p[0] - fxy.x * column[2], p[1] - fxy.y * column[2], 0);
            return cv::Point2d(q[0] / center[2], q[1] / center[2]);
        };
        const auto x = project_column(u), y = project_column(v);
        derivatives.push_back({x.dot(x), y.dot(y), x.dot(y), std::abs(det) / 2});
    }
    if (derivatives.empty())
        throw std::runtime_error("No source texture coverage on the chart");
    const double area = std::accumulate(derivatives.begin(), derivatives.end(), 0.,
                                        [](double a, const auto &b) { return a + b.area; });
    const auto weighted = [&](auto get) {
        std::vector<std::pair<double, double>> sample;
        for (const auto &d : derivatives)
            sample.emplace_back(get(d), d.area);
        std::sort(sample.begin(), sample.end());
        double mass = 0;
        for (const auto &[v, a] : sample)
            if ((mass += a) >= .95 * area)
                return v;
        return sample.back().first;
    };
    const double w = std::sqrt(weighted([](auto a) { return a.uu; })),
                 h = std::sqrt(weighted([](auto a) { return a.vv; }));
    if (!std::isfinite(w) || !std::isfinite(h) || std::min(w, h) < 1)
        throw std::runtime_error("Invalid projected atlas scale");
    const auto allowance = std::max(1., weighted([&](const auto &d) {
                                        const auto a = d.uu / (w * w), b = d.vv / (h * h), c = d.uv / (w * h);
                                        return std::sqrt(.5 * (a + b + std::hypot(a - b, 2 * c)));
                                    }));
    const auto aligned = [&](double axis) { return 16 * int(std::ceil((axis * allowance + 2 * gutter) / 16)); };
    if (w * h * allowance * allowance > 2.5e8)
        throw std::runtime_error("Source-derived atlas exceeds memory budget");
    return {aligned(w), aligned(h)};
}

struct Control {
    cv::Mat owners;
    std::array<cv::Mat, 3> appearance, quality;
};

cv::Mat graphcut_labels(const std::array<cv::Mat, 3> &appearance, const std::array<cv::Mat, 3> &quality) {
    const auto size = quality[0].size();
    cv::Mat best;
    cv::max(quality[0], quality[1], best);
    cv::max(best, quality[2], best);
    const cv::Mat cutoff = eligible_ratio * best;
    std::vector<int> active;
    std::vector<cv::UMat> cut, images;
    for (int i = 0; i < 3; ++i) {
        const cv::Mat eligible = (quality[i] > 0) & (quality[i] >= cutoff);
        if (cv::countNonZero(eligible)) {
            active.push_back(i);
            cut.emplace_back();
            eligible.copyTo(cut.back());
            images.push_back(appearance[i].getUMat(cv::ACCESS_READ));
        }
    }
    if (active.size() > 1) {
        cv::detail::GraphCutSeamFinder seam(cv::detail::GraphCutSeamFinderBase::COST_COLOR_GRAD);
        seam.find(images, std::vector<cv::Point>(active.size()), cut);
    }
    std::array<cv::Mat, 3> result;
    for (std::size_t i = 0; i < active.size(); ++i)
        result[active[i]] = cut[i].getMat(cv::ACCESS_READ);
    cv::Mat labels(size, CV_8S, cv::Scalar(-1));
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            int original = -1, selected = -1;
            float maximum = 0, maximum_cut = 0;
            for (int i = 0; i < 3; ++i) {
                const auto score = quality[i].at<float>(y, x);
                if (score > maximum) {
                    maximum = score;
                    original = i;
                }
                if (score > maximum_cut && !result[i].empty() && result[i].at<uchar>(y, x)) {
                    maximum_cut = score;
                    selected = i;
                }
            }
            labels.at<signed char>(y, x) = selected < 0 ? original : selected;
        }
    return labels;
}

Control choose_seams(const Mesh &mesh, const std::vector<cv::Vec3f> &normals, const std::array<Camera, 3> &cams,
                     cv::Size full) {
    const auto factor = std::min(1., 784. / std::max(full.width, full.height));
    const cv::Size control(std::max(1, cvRound(factor * full.width)),
                           std::max(1, cvRound(factor * full.height)));
    const auto r = draw_triangles(uv_pixels(mesh, control), mesh, control);
    Control out;
    out.owners = cv::Mat(control, CV_8S, cv::Scalar(-1));
    std::vector<cv::UMat> appearances(3), masks(3);
    for (int i = 0; i < 3; ++i) {
        out.appearance[i] = cv::Mat::zeros(control, CV_32FC3);
        out.quality[i] = cv::Mat::zeros(control, CV_32F);
        masks[i].create(control, CV_8U);
        masks[i].setTo(0);
    }
    bool shared = false;
    {
        std::array<cv::Mat, 3> accept;
        for (int i = 0; i < 3; ++i)
            accept[i] = masks[i].getMat(cv::ACCESS_WRITE);
        for (int y = 0; y < control.height; ++y)
            for (int x = 0; x < control.width; ++x) {
                const auto j = r.triangle.at<int>(y, x);
                if (j < 0)
                    continue;
                const auto p = point_at(mesh, normals, j, r.barycentric.at<cv::Vec2f>(y, x));
                const auto s = rank(cams, p, false);
                const auto winner = select(s);
                if (winner < 0)
                    continue;
                int eligible = 0;
                for (int i = 0; i < 3; ++i)
                    if (s[i].quality > 0) {
                        out.appearance[i].at<cv::Vec3f>(y, x) = rgb(cams[i].c.photo, s[i].photo);
                        out.quality[i].at<float>(y, x) = s[i].quality;
                        if (s[i].quality >= eligible_ratio * s[winner].quality) {
                            accept[i].at<uchar>(y, x) = 255;
                            ++eligible;
                        }
                    }
                shared |= eligible > 1;
            }
    }
    if (!shared)
        return out;
    std::vector<int> active;
    std::vector<cv::UMat> cut, images;
    for (int i = 0; i < 3; ++i)
        if (cv::countNonZero(masks[i])) {
            active.push_back(i);
            cut.push_back(masks[i]);
            images.push_back(out.appearance[i].getUMat(cv::ACCESS_READ));
        }
    cv::detail::GraphCutSeamFinder seam(cv::detail::GraphCutSeamFinderBase::COST_COLOR_GRAD);
    seam.find(images, std::vector<cv::Point>(active.size()), cut);
    std::array<cv::Mat, 3> result;
    for (std::size_t i = 0; i < active.size(); ++i)
        result[active[i]] = cut[i].getMat(cv::ACCESS_READ);
    for (int y = 0; y < control.height; ++y)
        for (int x = 0; x < control.width; ++x) {
            int uncut = -1, selected = -1;
            float best = 0, best_cut = 0;
            for (int i = 0; i < 3; ++i) {
                const auto weight = out.quality[i].at<float>(y, x);
                if (weight > best) {
                    best = weight;
                    uncut = i;
                }
                if (weight > best_cut && !result[i].empty() && result[i].at<uchar>(y, x)) {
                    best_cut = weight;
                    selected = i;
                }
            }
            if (selected >= 0 && selected != uncut)
                out.owners.at<signed char>(y, x) = selected;
        }
    return out;
}

cv::Mat normalized_blur(const cv::Mat &value, cv::Mat mask, double sigma) {
    mask.convertTo(mask, CV_32F);
    std::array<cv::Mat, 3> copies{mask, mask, mask};
    cv::Mat weight, numerator, mass;
    cv::merge(copies.data(), copies.size(), weight);
    cv::multiply(value, weight, numerator);
    cv::GaussianBlur(numerator, numerator, {}, sigma);
    cv::GaussianBlur(mask, mass, {}, sigma);
    copies.fill(cv::max(mass, 1e-6));
    cv::merge(copies.data(), copies.size(), weight);
    cv::divide(numerator, weight, numerator);
    return numerator;
}

cv::Mat distance_field(const cv::Mat &mask) {
    cv::Mat d;
    cv::distanceTransform(mask, d, cv::DIST_L2, 5);
    return d;
}

cv::Mat spread(const cv::Mat &value, double sigma) {
    cv::Mat blurred;
    const int divisor = std::max(1, int(sigma / 3));
    if (divisor == 1) {
        cv::GaussianBlur(value, blurred, {}, sigma);
    } else {
        cv::Mat small;
        cv::resize(value, small,
                   {std::max(1, cvRound(double(value.cols) / divisor)),
                    std::max(1, cvRound(double(value.rows) / divisor))},
                   0, 0, cv::INTER_AREA);
        cv::GaussianBlur(small, small, {}, sigma / divisor);
        cv::resize(small, blurred, value.size(), 0, 0, cv::INTER_LINEAR);
    }
    return blurred;
}

cv::Mat masked_spread(const cv::Mat &value, const cv::Mat &mask, double sigma) {
    cv::Mat weight, mass = cv::max(spread(mask, sigma), 1e-6);
    if (value.channels() == 1)
        return spread(value.mul(mask), sigma) / mass;
    const std::array<cv::Mat, 3> copies{mask, mask, mask}, masses{mass, mass, mass};
    cv::merge(copies.data(), 3, weight);
    cv::merge(masses.data(), 3, mass);
    cv::Mat result;
    cv::divide(spread(value.mul(weight), sigma), mass, result);
    return result;
}

cv::Mat source_boundaries(const cv::Mat &labels) {
    cv::Mat edge = cv::Mat::zeros(labels.size(), CV_8U);
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x) {
            const auto a = labels.at<signed char>(y, x);
            if (a < 0)
                continue;
            for (auto q : {cv::Point(x - 1, y), cv::Point(x, y - 1)})
                if (q.x >= 0 && q.y >= 0) {
                    const auto b = labels.at<signed char>(q);
                    if (b >= 0 && a != b)
                        edge.at<uchar>(q) = edge.at<uchar>(y, x) = 255;
                }
        }
    return edge;
}

// Continue the broad exposure inside each patch from its boundary and preserve
// the patch mean. Only the broad band is solved, at one third control resolution.
cv::Mat continue_exposure(const cv::Mat &bias, const cv::Mat &interior) {
    const cv::Size small(std::max(3, (bias.cols + 2) / 3), std::max(3, (bias.rows + 2) / 3));
    cv::Mat field, coverage;
    cv::resize(bias, field, small, 0, 0, cv::INTER_AREA);
    cv::Mat interior_float;
    interior.convertTo(interior_float, CV_32F, 1. / 255);
    cv::resize(interior_float, coverage, small, 0, 0, cv::INTER_AREA);
    cv::Mat mask = coverage > .95;
    mask.row(0).setTo(0);
    mask.row(mask.rows - 1).setTo(0);
    mask.col(0).setTo(0);
    mask.col(mask.cols - 1).setTo(0);
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);
    if (points.empty())
        return bias;
    cv::Mat index(small, CV_32S, cv::Scalar(-1)), group;
    const auto groups = cv::connectedComponents(mask, group, 4);
    for (std::size_t i = 0; i < points.size(); ++i)
        index.at<int>(points[i]) = int(i);
    const std::array<cv::Point, 4> offsets{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};
    std::vector<std::array<int, 4>> links(points.size());
    std::vector<cv::Vec4d> rhs(points.size()), solution(points.size()), residual(points.size()),
        direction(points.size()), product(points.size());
    double norm = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        rhs[i][3] = 1;
        for (int j = 0; j < 4; ++j) {
            const auto q = points[i] + offsets[j];
            links[i][j] = index.at<int>(q);
            if (links[i][j] < 0) {
                const auto color = field.at<cv::Vec3f>(q);
                rhs[i] += cv::Vec4d(color[0], color[1], color[2], 0);
            }
        }
        residual[i] = direction[i] = rhs[i];
        norm += rhs[i].dot(rhs[i]);
    }
    const double goal = std::max(1e-12, norm * 1e-12);
    for (int iteration = 0; iteration < 900 && norm > goal; ++iteration) {
        double denominator = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            product[i] = 4 * direction[i];
            for (auto j : links[i])
                if (j >= 0)
                    product[i] -= direction[j];
            denominator += direction[i].dot(product[i]);
        }
        if (denominator <= 0)
            break;
        const auto step = norm / denominator;
        double next = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            solution[i] += step * direction[i];
            residual[i] -= step * product[i];
            next += residual[i].dot(residual[i]);
        }
        for (std::size_t i = 0; i < points.size(); ++i)
            direction[i] = residual[i] + (next / norm) * direction[i];
        norm = next;
    }
    if (!std::isfinite(norm) || norm > goal * 100)
        return bias;
    std::vector<cv::Vec4d> patch(groups);
    for (std::size_t i = 0; i < points.size(); ++i) {
        auto &sum = patch[group.at<int>(points[i])];
        const auto color = field.at<cv::Vec3f>(points[i]);
        for (int k = 0; k < 3; ++k)
            sum[k] += color[k] - solution[i][k];
        sum[3] += solution[i][3];
    }
    cv::Mat change = cv::Mat::zeros(small, CV_32FC3);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &sum = patch[group.at<int>(points[i])];
        auto &delta = change.at<cv::Vec3f>(points[i]);
        for (int k = 0; k < 3; ++k)
            delta[k] = solution[i][k] + solution[i][3] * sum[k] / std::max(1e-8, sum[3]) -
                       field.at<cv::Vec3f>(points[i])[k];
    }
    cv::resize(change, change, bias.size(), 0, 0, cv::INTER_LINEAR);
    return bias + change;
}

struct PhotoBand {
    std::array<cv::Mat, 4> levels;
    cv::Mat tone, clearance, trust, detail, skin;
};

Json harmonize_face(cv::Mat &atlas, cv::Mat &owners, const Raster &native_chart, const Mesh &mesh,
                    const std::vector<cv::Vec3f> &normals, const std::array<Camera, 3> &cameras) {
    constexpr int control_limit = 1536;
    const auto scale = std::min(1., double(control_limit) / std::max(atlas.cols, atlas.rows));
    const cv::Size size(std::max(1, cvRound(scale * atlas.cols)), std::max(1, cvRound(scale * atlas.rows)));
    const auto chart = draw_triangles(uv_pixels(mesh, size), mesh, size);
    const double unit = std::max(size.width, size.height) / 1536.;
    const std::array<double, 4> sigma{std::max(.8, 1.5 * unit), std::max(.8, 6 * unit), std::max(.8, 16 * unit),
                                      std::max(.8, 44 * unit)};
    std::array<cv::Mat, 3> colors, quality, scores, appearance, masks, photos;
    std::array<PhotoBand, 3> bands;
    cv::Mat base, photographed;
    cv::resize(atlas, base, size, 0, 0, cv::INTER_AREA);
    base.convertTo(base, CV_32FC3);
    cv::resize(owners, photographed, size, 0, 0, cv::INTER_NEAREST_EXACT);
    cv::Mat preference = cv::Mat::zeros(size, CV_32F), previous_front = preference.clone();
    for (int i = 0; i < 3; ++i) {
        const auto &cam = cameras[i];
        cv::erode(cam.c.face, bands[i].skin, cv::Mat::ones(3, 3, CV_8U));
        const cv::Size small(std::max(1, cvRound(scale * cam.c.photo.cols)),
                             std::max(1, cvRound(scale * cam.c.photo.rows)));
        cv::resize(cam.c.photo, photos[i], small, 0, 0, cv::INTER_AREA);
        colors[i] = cv::Mat::zeros(size, CV_32FC3);
        quality[i] = cv::Mat::zeros(size, CV_32F);
    }
    cv::parallel_for_(cv::Range(0, size.height), [&](const cv::Range &rows) {
        for (int y = rows.start; y < rows.end; ++y)
            for (int x = 0; x < size.width; ++x) {
                const auto triangle = chart.triangle.at<int>(y, x);
                if (triangle < 0 || photographed.at<signed char>(y, x) < 0)
                    continue;
                const auto p = point_at(mesh, normals, triangle, chart.barycentric.at<cv::Vec2f>(y, x));
                for (int i = 0; i < 3; ++i) {
                    const auto &camera = cameras[i];
                    const auto s = sample(camera, p, false);
                    const cv::Point frame(cvRound(s.frame.x), cvRound(s.frame.y));
                    if (s.quality <= 0 || !bands[i].skin.at<uchar>(frame))
                        continue;
                    quality[i].at<float>(y, x) = s.quality;
                    const auto &photo = photos[i];
                    colors[i].at<cv::Vec3f>(y, x) =
                        rgb(photo, {(s.photo.x + .5) * photo.cols / camera.c.photo.cols - .5,
                                    (s.photo.y + .5) * photo.rows / camera.c.photo.rows - .5});
                    if (i == 0) {
                        const auto ray = camera.origin - p.point;
                        preference.at<float>(y, x) = fade(.71, .91, ray.dot(p.normal) / cv::norm(ray));
                        previous_front.at<float>(y, x) = sample(camera, p, true).quality;
                    }
                }
            }
    });
    for (int i = 0; i < 3; ++i) {
        auto &band = bands[i];
        const cv::Mat valid = quality[i] > 0;
        valid.convertTo(masks[i], CV_32F, 1. / 255);
        band.clearance = distance_field(valid);
        for (auto &distance : cv::Mat_<float>(band.clearance))
            distance = fade(1, std::max(3., 7 * unit), distance);
        scores[i] = masked_spread(quality[i], masks[i], sigma[1]).mul(band.clearance);
        for (int j = 0; j < 4; ++j)
            band.levels[j] = masked_spread(colors[i] - base, masks[i], sigma[j]);
        cv::Mat corrected = colors[i] - band.levels.back();
        cv::max(corrected, 0., corrected);
        cv::min(corrected, 255., appearance[i]);
        band.tone = cv::Mat::zeros(size, CV_32FC3);
    }
    const cv::Mat front_bias = 1 + 3 * preference;
    scores[0] = scores[0].mul(front_bias);
    const auto planned = graphcut_labels(appearance, scores);
    cv::Mat previous(size, CV_8S, cv::Scalar(-1)), overlap = cv::Mat::zeros(size, CV_8U);
    cv::Mat disputed = overlap.clone(), front_error = preference.clone();
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const float best =
                std::max({scores[0].at<float>(y, x), scores[1].at<float>(y, x), scores[2].at<float>(y, x)});
            const std::array<float, 3> old{previous_front.at<float>(y, x), quality[1].at<float>(y, x),
                                           quality[2].at<float>(y, x)};
            const auto old_winner = std::max_element(old.begin(), old.end());
            if (*old_winner > 0)
                previous.at<signed char>(y, x) = old_winner - old.begin();
            const auto difference = colors[0].at<cv::Vec3f>(y, x) - base.at<cv::Vec3f>(y, x);
            front_error.at<float>(y, x) =
                (std::abs(difference[0]) + std::abs(difference[1]) + std::abs(difference[2])) / 3;
            int shared = 0, old_shared = 0;
            for (int i = 0; i < 3; ++i) {
                shared += scores[i].at<float>(y, x) > .05 * best;
                old_shared += old[i] > 0 && old[i] >= .45 * *old_winner;
            }
            if (shared < 2)
                continue;
            overlap.at<uchar>(y, x) = 255;
            if (old_shared >= 2 || planned.at<signed char>(y, x) != previous.at<signed char>(y, x))
                disputed.at<uchar>(y, x) = 255;
        }
    if (!cv::countNonZero(overlap))
        return {{"applied", false}, {"reason", "No co-observed face for exposure matching"}};
    const auto old_edge = source_boundaries(previous);
    disputed |= old_edge;
    cv::Mat collar = distance_field(disputed == 0);
    auto front_match = masked_spread(front_error, masks[0], sigma[1]);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
            front_match.at<float>(y, x) = (1 - fade(5, 18, front_match.at<float>(y, x))) *
                                          bands[0].clearance.at<float>(y, x) * preference.at<float>(y, x);
    front_match = spread(front_match, sigma[1]);
    const auto front_distance = distance_field(planned != 0);
    const auto old_distance = distance_field(old_edge == 0);
    const auto new_distance = distance_field(source_boundaries(planned) == 0);
    const double edge_radius = std::max(sigma[1] + 1, sigma[2]);
    cv::Mat new_collar(size, CV_32F);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            auto &value = collar.at<float>(y, x);
            value = (1 - fade(std::max(2., 30 * unit), std::max(4., 82 * unit), value)) *
                    (1 - front_match.at<float>(y, x) *
                             (1 - fade(sigma[1], edge_radius, front_distance.at<float>(y, x))));
            new_collar.at<float>(y, x) = fade(sigma[1], edge_radius, old_distance.at<float>(y, x)) *
                                         (1 - fade(sigma[1], 2 * sigma[1], new_distance.at<float>(y, x)));
        }
    std::array<cv::Mat, 3> owned;
    for (int i = 0; i < 3; ++i) {
        auto &band = bands[i];
        const cv::Mat region = planned == i;
        region.convertTo(owned[i], CV_32F, 1. / 255);
        band.trust = collar.mul(band.clearance);
        band.levels.back() = continue_exposure(band.levels.back(), region & overlap & (band.trust > .95));
        band.detail = distance_field(region);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x)
                band.detail.at<float>(y, x) =
                    fade(std::max(1., 1.5 * unit), std::max(2., 6 * unit), band.detail.at<float>(y, x)) *
                    band.trust.at<float>(y, x) * (1 - new_collar.at<float>(y, x));
    }
    for (int level = 0; level < 3; ++level) {
        std::array<cv::Mat, 3> weight;
        for (int i = 0; i < 3; ++i)
            weight[i] = spread(owned[i], sigma[level]).mul(bands[i].clearance);
        const cv::Mat total = cv::max(weight[0] + weight[1] + weight[2], 1e-6);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x)
                for (int i = 0; i < 3; ++i) {
                    auto &band = bands[i];
                    band.tone.at<cv::Vec3f>(y, x) +=
                        (weight[i].at<float>(y, x) / total.at<float>(y, x)) *
                        (band.levels[level].at<cv::Vec3f>(y, x) - band.levels[level + 1].at<cv::Vec3f>(y, x));
                }
    }
    for (auto &band : bands) {
        const auto smooth = masked_spread(band.tone, band.trust, sigma[2]);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                auto &tone = band.tone.at<cv::Vec3f>(y, x);
                tone += (smooth.at<cv::Vec3f>(y, x) - tone) * new_collar.at<float>(y, x);
            }
    }
    std::vector<int> changed(atlas.rows);
    const double sx = double(size.width) / atlas.cols, sy = double(size.height) / atlas.rows;
    cv::parallel_for_(cv::Range(0, atlas.rows), [&](const cv::Range &rows) {
        for (int y = rows.start; y < rows.end; ++y)
            for (int x = 0; x < atlas.cols; ++x) {
                auto &owner = owners.at<signed char>(y, x);
                if (owner < 0)
                    continue;
                const cv::Point2d q((x + .5) * sx - .5, (y + .5) * sy - .5);
                const int chosen = planned.at<signed char>(cvRound(q.y), cvRound(q.x));
                if (chosen < 0 || lerp_at<float>(collar, q) < .002)
                    continue;
                const auto p = point_at(mesh, normals, native_chart.triangle.at<int>(y, x),
                                        native_chart.barycentric.at<cv::Vec2f>(y, x));
                auto &color = atlas.at<cv::Vec3b>(y, x);
                const cv::Vec3f previous_color(color);
                cv::Vec3f delta{};
                Sample frontal;
                float detail_strength = 0;
                for (int i = 0; i < 3; ++i) {
                    const auto &band = bands[i];
                    const float trust = lerp_at<float>(band.trust, q);
                    if (trust < .002)
                        continue;
                    const auto s = sample(cameras[i], p, false);
                    if (s.quality <= 0 || !band.skin.at<uchar>(cvRound(s.frame.y), cvRound(s.frame.x)))
                        continue;
                    if (i == 0)
                        frontal = s;
                    delta += lerp_at<cv::Vec3f>(band.tone, q) * trust;
                    if (i == chosen) {
                        detail_strength = lerp_at<float>(band.detail, q);
                        delta += detail_strength * (rgb(cameras[i].c.photo, s.photo) - previous_color -
                                                    lerp_at<cv::Vec3f>(band.levels[0], q));
                    }
                }
                // Protect a reliable forward-facing observation wherever a
                // proposed correction would increase its rendering error.
                if (frontal.strict && frontal.quality > .04) {
                    const auto match = rgb(cameras[0].c.photo, frontal.photo);
                    const double before = cv::norm(previous_color - match, cv::NORM_L1) / 3.;
                    const double after = cv::norm(previous_color + delta - match, cv::NORM_L1) / 3.;
                    const auto gate = 1 - lerp_at<float>(preference, q) * fade(.04, .17, frontal.quality) *
                                              fade(.25, 3.5, after - before);
                    delta *= gate;
                    detail_strength *= gate;
                }
                if (detail_strength >= .999)
                    owner = chosen;
                const cv::Vec3b candidate = previous_color + delta;
                changed[y] += candidate != color;
                color = candidate;
            }
    });
    const auto updates = std::accumulate(changed.begin(), changed.end(), 0);
    return {{"applied", updates > 0}, {"changed_texels", updates}, {"control_wh", {size.width, size.height}}};
}

// The owner mask is held fixed. Along jointly photographed seams the desired
// gradient is measured from the original views, with native atlas jumps
// supplying the current gradient. A screened Poisson solve spreads the change.
Json level_seams(cv::Mat &texture, const cv::Mat &source, const Control &control) {
    const auto size = control.owners.size();
    cv::Mat labels;
    cv::resize(source, labels, size, 0, 0, cv::INTER_NEAREST);
    std::array<cv::Mat, 3> valid, low;
    for (int i = 0; i < 3; ++i) {
        valid[i] = control.quality[i] > 0;
        low[i] = normalized_blur(control.appearance[i], valid[i], 2);
    }
    struct Field {
        cv::Mat value, count;
    };
    std::array<std::array<Field, 3>, 2> measured;
    for (auto &axis : measured)
        for (auto &f : axis) {
            f.value = cv::Mat::zeros(size, CV_32FC3);
            f.count = cv::Mat::zeros(size, CV_32F);
        }
    const auto pair = [](int a, int b) { return a + b - 1; };
    const std::array<cv::Point, 2> directions{{{1, 0}, {0, 1}}};
    for (int y = 0; y < source.rows; ++y)
        for (int x = 0; x < source.cols; ++x) {
            const int a = source.at<signed char>(y, x);
            if (a < 0)
                continue;
            const cv::Point tile(std::min(size.width - 1, int((x + .5) * size.width / source.cols)),
                                 std::min(size.height - 1, int((y + .5) * size.height / source.rows)));
            for (int axis = 0; axis < 2; ++axis) {
                const auto q = cv::Point(x, y) + directions[axis];
                if (q.x >= source.cols || q.y >= source.rows)
                    continue;
                const int b = source.at<signed char>(q);
                if (b < 0 || a == b)
                    continue;
                auto &e = measured[axis][pair(a, b)];
                const auto delta = (a < b ? 1 : -1) * (cv::Vec3f(texture.at<cv::Vec3b>(y, x)) -
                                                       cv::Vec3f(texture.at<cv::Vec3b>(q)));
                for (int c = 0; c < 3; ++c)
                    e.value.at<cv::Vec3f>(tile)[c] += std::clamp(delta[c], -32.f, 32.f);
                e.count.at<float>(tile) += 1;
            }
        }
    for (auto &axis : measured)
        for (auto &f : axis) {
            cv::GaussianBlur(f.count, f.count, {}, 2.2);
            cv::GaussianBlur(f.value, f.value, {}, 2.2);
            for (int y = 0; y < size.height; ++y)
                for (int x = 0; x < size.width; ++x)
                    f.value.at<cv::Vec3f>(y, x) /= std::max(1e-6f, f.count.at<float>(y, x));
        }
    struct Edge {
        int a, b;
        double weight;
        cv::Vec3f gap;
    };
    std::vector<Edge> edges;
    cv::Mat seam = cv::Mat::zeros(size, CV_8U);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const cv::Point p(x, y);
            const int a = labels.at<signed char>(p);
            if (a < 0)
                continue;
            for (int axis = 0; axis < 2; ++axis) {
                const auto q = p + directions[axis];
                if (q.x >= size.width || q.y >= size.height)
                    continue;
                const int b = labels.at<signed char>(q);
                if (b < 0)
                    continue;
                Edge e{y * size.width + x, q.y * size.width + q.x, 1, {}};
                if (a != b && measured[axis][pair(a, b)].count.at<float>(p) > .08f) {
                    int votes = 0;
                    cv::Vec3f delta{};
                    for (int i = 0; i < 3; ++i)
                        if (valid[i].at<uchar>(p) && valid[i].at<uchar>(q)) {
                            const auto local = low[i].at<cv::Vec3f>(p) - low[i].at<cv::Vec3f>(q);
                            if (cv::norm(local, cv::NORM_INF) <= 26) {
                                delta += local;
                                ++votes;
                            }
                        }
                    if (votes) {
                        const double step =
                            axis == 0 ? double(size.width) / source.cols : double(size.height) / source.rows;
                        const auto correction =
                            delta * (step / votes) -
                            (a < b ? 1 : -1) * measured[axis][pair(a, b)].value.at<cv::Vec3f>(p);
                        for (int i = 0; i < 3; ++i)
                            e.gap[i] = std::clamp(correction[i], -18.f, 18.f);
                        seam.at<uchar>(p) = seam.at<uchar>(q) = 255;
                        e.weight = 8;
                    }
                }
                edges.push_back(e);
            }
        }
    if (!cv::countNonZero(seam))
        return {{"applied", false}, {"reason", "No co-observed seams"}};
    const auto dist = distance_field(seam == 0), border = distance_field(labels >= 0);
    const double band = std::min(size.width, size.height) * .12;
    const cv::Mat active = (labels >= 0) & (dist < band) & (border > 2);
    std::vector<int> index(active.total(), -1);
    int count = 0;
    for (std::size_t i = 0; i < active.total(); ++i)
        if (active.ptr<uchar>()[i])
            index[i] = count++;
    if (!count)
        return {{"applied", false}, {"reason", "Seams coincide with silhouette"}};
    std::vector<double> diagonal(count, .0015);
    std::vector<cv::Vec3d> rhs(count);
    std::vector<Edge> links;
    for (auto e : edges) {
        const int a = index[e.a], b = index[e.b];
        if (a >= 0) {
            diagonal[a] += e.weight;
            rhs[a] += e.weight * cv::Vec3d(e.gap);
        }
        if (b >= 0) {
            diagonal[b] += e.weight;
            rhs[b] -= e.weight * cv::Vec3d(e.gap);
        }
        if (a >= 0 && b >= 0)
            links.push_back({a, b, e.weight, {}});
    }
    cv::Mat result = cv::Mat::zeros(size, CV_32FC3);
    for (int c = 0; c < 3; ++c) {
        std::vector<double> x(count), r(count), z(count), p(count), product(count);
        for (int i = 0; i < count; ++i) {
            r[i] = rhs[i][c];
            p[i] = z[i] = r[i] / diagonal[i];
        }
        const auto dot = [&](const auto &a, const auto &b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
        };
        const auto tolerance = std::max(1e-6, 1e-5 * std::sqrt(dot(r, r)));
        double previous = dot(r, z);
        for (int iteration = 0; iteration < 850 && std::sqrt(dot(r, r)) > tolerance; ++iteration) {
            for (int i = 0; i < count; ++i)
                product[i] = diagonal[i] * p[i];
            for (auto e : links) {
                product[e.a] -= e.weight * p[e.b];
                product[e.b] -= e.weight * p[e.a];
            }
            const auto denom = dot(p, product);
            if (denom <= 0)
                break;
            const auto factor = previous / denom;
            for (int i = 0; i < count; ++i) {
                x[i] += factor * p[i];
                r[i] -= factor * product[i];
                z[i] = r[i] / diagonal[i];
            }
            const auto current = dot(r, z);
            for (int i = 0; i < count; ++i)
                p[i] = z[i] + current / previous * p[i];
            previous = current;
        }
        if (std::sqrt(dot(r, r)) > tolerance || !std::isfinite(previous))
            return {{"applied", false}, {"reason", "Correction solve did not converge"}};
        for (std::size_t i = 0; i < index.size(); ++i)
            if (index[i] >= 0) {
                const auto taper = std::clamp((border.ptr<float>()[i] - 2) / 5., 0., 1.) *
                                   std::clamp((band - dist.ptr<float>()[i]) / (band * .5), 0., 1.);
                result.ptr<cv::Vec3f>()[i][c] = taper * std::clamp(x[index[i]], -18., 18.);
            }
    }
    std::array<cv::Mat, 3> by_owner, own_mask;
    for (int i = 0; i < 3; ++i) {
        by_owner[i] = cv::Mat::zeros(size, CV_32FC3);
        result.copyTo(by_owner[i], labels == i);
        const cv::Mat mask = labels == i;
        mask.convertTo(own_mask[i], CV_32F, 1. / 255.);
    }
    cv::Mat candidate = texture.clone();
    const auto apply = [&](int y, int x, int owner) {
        const cv::Vec3f photo(texture.at<cv::Vec3b>(y, x));
        const cv::Point2d p((x + .5) * size.width / source.cols - .5,
                            (y + .5) * size.height / source.rows - .5);
        const auto darkness = std::clamp((std::max({photo[0], photo[1], photo[2]}) - 22) / 48., 0., 1.);
        const auto offset =
            lerp_at<cv::Vec3f>(by_owner[owner], p) / std::max(.25f, lerp_at<float>(own_mask[owner], p));
        return cv::Vec3b(photo + darkness * offset);
    };
    cv::parallel_for_(cv::Range(0, source.rows), [&](const cv::Range &rows) {
        for (int y = rows.start; y < rows.end; ++y)
            for (int x = 0; x < source.cols; ++x) {
                const int owner = source.at<signed char>(y, x);
                if (owner >= 0)
                    candidate.at<cv::Vec3b>(y, x) = apply(y, x, owner);
            }
    });
    double before = 0, after = 0;
    std::size_t n = 0;
    std::array<std::vector<float>, 2> errors;
    for (int y = 0; y < source.rows; ++y)
        for (int x = 0; x < source.cols; ++x) {
            const int owner = source.at<signed char>(y, x);
            if (owner < 0)
                continue;
            const int j = std::min(size.width - 1, x * size.width / source.cols),
                      k = std::min(size.height - 1, y * size.height / source.rows);
            if (!active.at<uchar>(k, j) || dist.at<float>(k, j) >= 3)
                continue;
            for (auto d : directions) {
                const auto q = cv::Point(x, y) + d;
                if (q.x >= source.cols || q.y >= source.rows)
                    continue;
                const int next = source.at<signed char>(q);
                if (next < 0 || next == owner)
                    continue;
                const auto measure = [&](const cv::Mat &atlas) {
                    return cv::norm(cv::Vec3f(atlas.at<cv::Vec3b>(y, x)) - cv::Vec3f(atlas.at<cv::Vec3b>(q)),
                                    cv::NORM_L1) /
                           3;
                };
                const double a = measure(texture), b = measure(candidate);
                before += a;
                after += b;
                ++n;
                errors[0].push_back(a);
                errors[1].push_back(b);
            }
        }
    const auto p90 = [](std::vector<float> &data) {
        const auto p = data.begin() + int(.90 * (data.size() - 1));
        std::nth_element(data.begin(), p, data.end());
        return *p;
    };
    const bool accepted = n && after < before && p90(errors[1]) <= p90(errors[0]);
    if (accepted)
        texture = std::move(candidate);
    return {{"applied", accepted},
            {"native_seam_edges", n},
            {"mean_before", before / std::max<std::size_t>(n, 1)},
            {"mean_candidate", after / std::max<std::size_t>(n, 1)}};
}

void close_chart(cv::Mat &texture, const cv::Mat &labels) {
    const cv::Mat photo = labels >= 0, covered = labels >= unobserved;
    cv::Mat dist, ids;
    const auto lookup = [&](const cv::Mat &inside) {
        cv::distanceTransform(inside == 0, dist, ids, cv::DIST_L2, 5, cv::DIST_LABEL_PIXEL);
        std::vector<cv::Vec3b> values(cv::countNonZero(inside) + 1);
        for (int y = 0; y < texture.rows; ++y)
            for (int x = 0; x < texture.cols; ++x)
                if (inside.at<uchar>(y, x))
                    values[ids.at<int>(y, x)] = texture.at<cv::Vec3b>(y, x);
        return values;
    };
    {
        const auto map = lookup(photo);
        for (int y = 0; y < texture.rows; ++y)
            for (int x = 0; x < texture.cols; ++x)
                if (labels.at<signed char>(y, x) == unobserved)
                    texture.at<cv::Vec3b>(y, x) = map[ids.at<int>(y, x)];
    }
    const cv::Size size(std::max(1, texture.cols / 8), std::max(1, texture.rows / 8));
    cv::Mat chart, pixels, weights, distinct;
    texture.copyTo(chart, covered);
    cv::resize(chart, pixels, size, 0, 0, cv::INTER_AREA);
    pixels.convertTo(pixels, CV_32FC3);
    cv::resize(covered, weights, size, 0, 0, cv::INTER_AREA);
    cv::resize(photo, distinct, size, 0, 0, cv::INTER_NEAREST);
    auto fine = normalized_blur(pixels, weights, 2.2), broad = normalized_blur(pixels, weights, 14);
    const auto support = distance_field(distinct == 0);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            auto &color = fine.at<cv::Vec3f>(y, x);
            color += fade(4, 26, support.at<float>(y, x)) * (broad.at<cv::Vec3f>(y, x) - color);
        }
    for (int y = 0; y < texture.rows; ++y)
        for (int x = 0; x < texture.cols; ++x)
            if (labels.at<signed char>(y, x) == unobserved)
                texture.at<cv::Vec3b>(y, x) =
                    lerp_at<cv::Vec3f>(fine, {(x + .5) * size.width / texture.cols - .5,
                                              (y + .5) * size.height / texture.rows - .5});
    const auto padding = lookup(covered);
    for (int y = 0; y < texture.rows; ++y)
        for (int x = 0; x < texture.cols; ++x)
            if (!covered.at<uchar>(y, x) && dist.at<float>(y, x) <= gutter)
                texture.at<cv::Vec3b>(y, x) = padding[ids.at<int>(y, x)];
}
} // namespace

cv::Mat mesh_depth(const Mesh &mesh, const Capture &view) {
    std::vector<cv::Point2f> position;
    std::vector<float> z;
    position.reserve(mesh.xyz.size());
    z.reserve(mesh.xyz.size());
    for (auto p : mesh.xyz) {
        const auto local = camera_point(view.pose, p);
        position.emplace_back(pixel(view.intrinsic, local));
        z.push_back(local[2]);
    }
    return draw_triangles(position, mesh, view.depth.size(), z).depth;
}

Json compare_capture(const BakedSurface &baked, const Captures &views, const fs::path &output) {
    const cv::Size tile(320, 420);
    cv::Mat panel(tile.height * 3, tile.width * 3, CV_8UC3, cv::Scalar(30, 30, 30));
    std::vector<cv::Mat> mip{baked.texture};
    for (int i = 0; i < 5; ++i) {
        const auto &previous = mip.back();
        cv::Mat next;
        cv::resize(previous, next, {std::max(1, previous.cols / 2), std::max(1, previous.rows / 2)}, 0, 0,
                   cv::INTER_AREA);
        mip.push_back(std::move(next));
    }
    Json report;
    for (int cam = 0; cam < 3; ++cam) {
        const auto &v = views[cam];
        std::vector<cv::Point2f> position;
        std::vector<float> z;
        for (auto p : baked.mesh.xyz) {
            const auto local = camera_point(v.pose, p);
            position.emplace_back(pixel(v.intrinsic, local));
            z.push_back(local[2]);
        }
        const auto screen = draw_triangles(position, baked.mesh, v.depth.size(), z, true);
        const cv::Mat present = screen.triangle >= 0;
        const auto visible = cv::countNonZero(present);
        if (!visible)
            throw std::runtime_error("Empty camera re-projection");
        cv::Mat uv(screen.triangle.size(), CV_32FC2, cv::Scalar(-1, -1));
        for (int y = 0; y < uv.rows; ++y)
            for (int x = 0; x < uv.cols; ++x) {
                const auto id = screen.triangle.at<int>(y, x);
                if (id < 0)
                    continue;
                const auto face = baked.mesh.faces[id];
                const auto ab = screen.barycentric.at<cv::Vec2f>(y, x);
                const auto p = ab[0] * baked.mesh.uv[face[0]] + ab[1] * baked.mesh.uv[face[1]] +
                               (1 - ab[0] - ab[1]) * baked.mesh.uv[face[2]];
                uv.at<cv::Vec2f>(y, x) = {float(p.x), float(1 - p.y)};
            }
        cv::Mat rendered(uv.size(), CV_8UC3, cv::Scalar(30, 30, 30)), photo;
        cv::resize(v.photo, photo, uv.size(), 0, 0, cv::INTER_AREA);
        double error = 0;
        int measured = 0;
        for (int y = 0; y < uv.rows; ++y)
            for (int x = 0; x < uv.cols; ++x)
                if (present.at<uchar>(y, x)) {
                    const auto uv0 = uv.at<cv::Vec2f>(y, x);
                    double footprint = 1;
                    for (const auto offset : std::array<cv::Point, 2>{{{1, 0}, {0, 1}}}) {
                        const auto q = cv::Point(x, y) + offset;
                        if (q.x >= uv.cols || q.y >= uv.rows || !present.at<uchar>(q))
                            continue;
                        const auto d = uv.at<cv::Vec2f>(q) - uv0;
                        footprint = std::max(footprint, std::hypot(double(d[0]) * mip.front().cols,
                                                                   double(d[1]) * mip.front().rows));
                    }
                    const double lod = std::min(double(mip.size() - 1), std::log2(footprint));
                    const int low = int(lod), high = std::min(low + 1, int(mip.size()) - 1);
                    const auto color = [&](int level) {
                        return rgb(mip[level], {uv0[0] * mip[level].cols - .5, uv0[1] * mip[level].rows - .5});
                    };
                    auto &p = rendered.at<cv::Vec3b>(y, x);
                    p = color(low) + (lod - low) * (color(high) - color(low));
                    if (v.face.at<uchar>(y, x)) {
                        error += cv::norm(cv::Vec3f(p) - cv::Vec3f(photo.at<cv::Vec3b>(y, x)), cv::NORM_L1) / 3;
                        ++measured;
                    }
                }
        auto coverage = [&](const cv::Mat &mask) -> Json {
            const auto n = cv::countNonZero(mask);
            if (!n)
                return nullptr;
            return double(cv::countNonZero(present & (mask > 0))) / n;
        };
        report[names[cam]] = {{"head_iou", double(cv::countNonZero(present & (v.grid_mask > 0))) /
                                               cv::countNonZero(present | (v.grid_mask > 0))},
                              {"face_coverage", coverage(v.face)},
                              {"ear_coverage", coverage(v.ear)},
                              {"rgb_mae_on_visible_face", measured ? Json(error / measured) : Json(nullptr)}};
        const cv::Rect area =
            (cv::boundingRect(present | (v.grid_mask > 0)) + cv::Size(20, 20) - cv::Point(10, 10)) &
            cv::Rect({}, photo.size());
        cv::Mat over = photo.clone(), mix;
        cv::addWeighted(photo, .5, rendered, .5, 0, mix);
        mix.copyTo(over, present);
        const std::array<cv::Mat, 3> pictures{photo, rendered, over};
        const std::array<const char *, 3> titles{"Cross photo", "C++ render", "50% overlay"};
        const auto scale = std::min(double(tile.width) / area.width, double(tile.height - 24) / area.height);
        for (int i = 0; i < 3; ++i) {
            cv::Mat image;
            cv::resize(pictures[i](area), image, {}, scale, scale, cv::INTER_AREA);
            image.copyTo(panel(cv::Rect(i * tile.width + (tile.width - image.cols) / 2, cam * tile.height + 24,
                                        image.cols, image.rows)));
            cv::putText(panel, std::string(names[cam]) + " / " + titles[i],
                        {i * tile.width + 8, cam * tile.height + 17}, cv::FONT_HERSHEY_SIMPLEX, .5,
                        {235, 235, 235}, 1, cv::LINE_AA);
        }
    }
    if (!cv::imwrite(output.string(), panel))
        throw std::runtime_error("Cannot write photo comparison");
    return report;
}

BakedSurface bake(Mesh mesh, const Captures &views) {
    cv::Point2d minimum(2, 2), maximum(-1, -1);
    for (auto p : mesh.uv) {
        minimum.x = std::min(minimum.x, p.x);
        minimum.y = std::min(minimum.y, p.y);
        maximum.x = std::max(maximum.x, p.x);
        maximum.y = std::max(maximum.y, p.y);
    }
    const auto span = maximum - minimum;
    if (std::min(span.x, span.y) < 1e-8)
        throw std::runtime_error("Empty UV span");
    for (auto &p : mesh.uv)
        p = {(p.x - minimum.x) / span.x, (p.y - minimum.y) / span.y};
    const auto norms = vertex_normals(mesh);
    const std::array<Camera, 3> cameras{Camera(views[0], mesh), Camera(views[1], mesh), Camera(views[2], mesh)};
    const auto wh = native_layout(mesh, cameras);
    for (auto &p : mesh.uv)
        p = {(p.x * (wh.width - 2 * gutter) + gutter) / wh.width,
             (p.y * (wh.height - 2 * gutter) + gutter) / wh.height};
    const auto control = choose_seams(mesh, norms, cameras, wh);
    cv::Mat native_plan;
    cv::resize(control.owners, native_plan, wh, 0, 0, cv::INTER_NEAREST_EXACT);
    cv::Mat atlas(wh, CV_8UC3, cv::Scalar(0, 0, 0)), owner(wh, CV_8S, cv::Scalar(invisible));
    std::vector<std::array<std::size_t, 3>> recovered(wh.height);
    std::size_t overlap = 0;
    {
        const auto r = draw_triangles(uv_pixels(mesh, wh), mesh, wh);
        overlap = r.overlap;
        if (overlap)
            throw std::runtime_error("Overlapping UV triangle interiors");
        cv::parallel_for_(cv::Range(0, wh.height), [&](const cv::Range &rows) {
            for (int y = rows.start; y < rows.end; ++y)
                for (int x = 0; x < wh.width; ++x) {
                    const auto i = r.triangle.at<int>(y, x);
                    if (i < 0)
                        continue;
                    const auto p = point_at(mesh, norms, i, r.barycentric.at<cv::Vec2f>(y, x));
                    const auto s = rank(cameras, p, true);
                    int chosen = select(s);
                    if (chosen < 0) {
                        owner.at<signed char>(y, x) = unobserved;
                        continue;
                    }
                    const int planned = native_plan.at<signed char>(y, x);
                    if (planned >= 0 && s[planned].quality >= eligible_ratio * s[chosen].quality)
                        chosen = planned;
                    cv::Vec3f tone{}, high{};
                    double total = 0;
                    for (int c = 0; c < 3; ++c)
                        if (s[c].quality > 0) {
                            const auto low = rgb(cameras[c].low, s[c].photo);
                            const auto weight = s[c].quality * s[c].quality;
                            tone += weight * low;
                            total += weight;
                            if (c == chosen)
                                high = rgb(cameras[c].c.photo, s[c].photo) - low;
                        }
                    atlas.at<cv::Vec3b>(y, x) = tone / std::max(total, 1e-18) + high;
                    owner.at<signed char>(y, x) = chosen;
                }
        });
        const auto leveling = level_seams(atlas, owner, control);
        const auto harmonization = harmonize_face(atlas, owner, r, mesh, norms, cameras);
        cv::parallel_for_(cv::Range(0, wh.height), [&](const cv::Range &rows) {
            for (int y = rows.start; y < rows.end; ++y)
                for (int x = 0; x < wh.width; ++x) {
                    auto &label = owner.at<signed char>(y, x);
                    if (label != unobserved)
                        continue;
                    const auto p =
                        point_at(mesh, norms, r.triangle.at<int>(y, x), r.barycentric.at<cv::Vec2f>(y, x));
                    std::array<Sample, 3> s;
                    for (int i = 0; i < 3; ++i)
                        s[i] = sample(cameras[i], p, false, true);
                    const int chosen = select(s);
                    if (chosen >= 0) {
                        atlas.at<cv::Vec3b>(y, x) = rgb(cameras[chosen].c.photo, s[chosen].photo);
                        label = chosen;
                        ++recovered[y][chosen];
                    }
                }
        });
        const int covered = cv::countNonZero(owner >= unobserved), supported = cv::countNonZero(owner >= 0);
        if (!supported)
            throw std::runtime_error("No photographed chart texels");
        Json report{{"atlas_wh", {wh.width, wh.height}},
                    {"vertices", mesh.xyz.size()},
                    {"triangles", mesh.faces.size()},
                    {"covered_texels", covered},
                    {"photographic_projection_fraction", double(supported) / covered},
                    {"atlas_interior_overlap_samples", overlap},
                    {"seam_leveling", leveling},
                    {"face_harmonization", harmonization}};
        for (int i = 0; i < 3; ++i)
            report["recovered_face_photo_texels"][names[i]] =
                std::accumulate(recovered.begin(), recovered.end(), std::size_t(0),
                                [i](std::size_t a, const auto &b) { return a + b[i]; });
        close_chart(atlas, owner);
        return {std::move(mesh), norms, std::move(atlas), std::move(owner), std::move(report)};
    }
}
} // namespace face
