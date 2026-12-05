#include "radial.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>

namespace face {
namespace {
constexpr double radians = CV_PI / 180;
constexpr int view_count = 3;

struct Extents {
    double left, right, top, bottom;
    double yaw(int x, int width) const { return left + (right - left) * x / (width - 1); }
    double pitch(int y, int height) const { return top + (bottom - top) * y / (height - 1); }
};
cv::Vec3d direction(double yaw, double pitch) {
    return {std::cos(pitch) * std::sin(yaw), std::sin(pitch), -std::cos(pitch) * std::cos(yaw)};
}

cv::Mat gauss(const cv::Mat &src, double sigma, cv::Size axes = {}) {
    const int radius = int(4 * sigma + .5);
    if (axes.empty())
        axes = {2 * radius + 1, 2 * radius + 1};
    cv::Mat dst;
    cv::GaussianBlur(src, dst, axes, sigma, sigma, cv::BORDER_REFLECT);
    return dst;
}

double quantile(std::vector<double> values, double q) {
    if (values.empty())
        throw std::runtime_error("Empty depth evidence");
    const double p = q * (values.size() - 1);
    const auto i = values.begin() + std::size_t(p);
    std::nth_element(values.begin(), i, values.end());
    return p == std::floor(p) ? *i : *i + (p - std::floor(p)) * (*std::min_element(i + 1, values.end()) - *i);
}

// Squared Euclidean distance transform with source indices, using a lower
// envelope of one-dimensional parabolas after the exact column pass.
struct Nearest {
    cv::Mat distance, index;
    explicit Nearest(const cv::Mat &present)
        : distance(present.size(), CV_32F), index(present.size(), CV_32SC2) {
        const int h = present.rows, w = present.cols;
        cv::Mat vertical(present.size(), CV_32S, cv::Scalar(-1));
        for (int x = 0; x < w; ++x) {
            int last = -1;
            for (int y = 0; y < h; ++y) {
                if (present.at<uchar>(y, x))
                    last = y;
                vertical.at<int>(y, x) = last;
            }
            last = -1;
            for (int y = h - 1; y >= 0; --y) {
                if (present.at<uchar>(y, x))
                    last = y;
                auto &a = vertical.at<int>(y, x);
                if (last >= 0 && (a < 0 || last - y < y - a))
                    a = last;
            }
        }
        std::vector<int> site(w);
        std::vector<double> boundary(w + 1), weight(w);
        for (int y = 0; y < h; ++y) {
            int end = -1;
            for (int x = 0; x < w; ++x) {
                const int seen = vertical.at<int>(y, x);
                if (seen < 0)
                    continue;
                weight[x] = double(seen - y) * (seen - y);
                double start = -std::numeric_limits<double>::infinity();
                for (; end >= 0; --end) {
                    const int p = site[end];
                    start = ((weight[x] + double(x) * x) - (weight[p] + double(p) * p)) / (2. * (x - p));
                    if (start > boundary[end])
                        break;
                }
                ++end;
                site[end] = x;
                boundary[end] = end == 0 ? -std::numeric_limits<double>::infinity() : start;
            }
            if (end < 0)
                throw std::runtime_error("Distance transform has no supported cells");
            boundary[end + 1] = std::numeric_limits<double>::infinity();
            int active = 0;
            for (int x = 0; x < w; ++x) {
                while (boundary[active + 1] < x)
                    ++active;
                const int nx = site[active];
                distance.at<float>(y, x) = std::sqrt(double(x - nx) * (x - nx) + weight[nx]);
                index.at<cv::Vec2i>(y, x) = {nx, vertical.at<int>(y, nx)};
            }
        }
    }
    cv::Point at(int y, int x) const {
        const auto p = index.at<cv::Vec2i>(y, x);
        return {p[0], p[1]};
    }
};

cv::Mat largest(const cv::Mat &binary) {
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(binary, labels, stats, centers, 4);
    if (count <= 1)
        throw std::runtime_error("No connected head surface");
    int best = 1;
    for (int i = 2; i < count; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(best, cv::CC_STAT_AREA))
            best = i;
    return labels == best;
}

cv::Mat holes(const cv::Mat &domain, double area_limit) {
    cv::Mat labels, stats, center;
    int size = cv::connectedComponentsWithStats(domain == 0, labels, stats, center, 4);
    std::vector<bool> inside(size, false);
    for (int i = 1; i < size; ++i) {
        const auto *k = stats.ptr<int>(i);
        inside[i] = k[cv::CC_STAT_LEFT] > 0 && k[cv::CC_STAT_TOP] > 0 && k[cv::CC_STAT_AREA] < area_limit &&
                    k[cv::CC_STAT_LEFT] + k[cv::CC_STAT_WIDTH] < domain.cols &&
                    k[cv::CC_STAT_TOP] + k[cv::CC_STAT_HEIGHT] < domain.rows;
    }
    auto out = domain.clone();
    for (int y = 0; y < out.rows; ++y)
        for (int x = 0; x < out.cols; ++x)
            if (inside[labels.at<int>(y, x)])
                out.at<uchar>(y, x) = 255;
    return out;
}

cv::Mat propagate(const cv::Mat &seed, const cv::Mat &allow) {
    cv::Mat labels;
    const int n = cv::connectedComponents(allow, labels, 4);
    std::vector<bool> keep(n, false);
    for (int y = 0; y < seed.rows; ++y)
        for (int x = 0; x < seed.cols; ++x)
            if (seed.at<uchar>(y, x) && allow.at<uchar>(y, x))
                keep[labels.at<int>(y, x)] = true;
    cv::Mat output(seed.size(), CV_8U);
    for (int y = 0; y < seed.rows; ++y)
        for (int x = 0; x < seed.cols; ++x)
            output.at<uchar>(y, x) = keep[labels.at<int>(y, x)] ? 255 : 0;
    return output;
}

cv::Mat distance(const cv::Mat &foreground, int mask = cv::DIST_MASK_PRECISE) {
    cv::Mat result;
    cv::distanceTransform(foreground, result, cv::DIST_L2, mask);
    return result;
}

double interpolated(const cv::Mat &im, cv::Point2d xy, double border) {
    const int x = int(std::floor(xy.x)), y = int(std::floor(xy.y));
    const auto value = [&](int j, int k) {
        return j >= 0 && k >= 0 && j < im.cols && k < im.rows ? im.at<float>(k, j) : border;
    };
    const double u = std::round((xy.x - x) * 32) / 32, v = std::round((xy.y - y) * 32) / 32;
    return (1 - v) * ((1 - u) * value(x, y) + u * value(x + 1, y)) +
           v * ((1 - u) * value(x, y + 1) + u * value(x + 1, y + 1));
}

struct Evidence {
    cv::Mat known, valid, interior, neighborhood, crown, jaw, measured, silhouette;
    cv::Matx44d inverse;
};
std::array<Evidence, 3> find_fringe(const Captures &views) {
    std::array<Evidence, 3> state;
    for (int i = 0; i < view_count; ++i) {
        const auto &c = views[i];
        auto &a = state[i];
        a.valid = c.valid > 0;
        if (!c.limit.empty() && !c.envelope.empty())
            a.valid &= c.limit > 0;
        a.known = a.valid & (c.grid_mask > 0);
        a.interior = (distance(c.grid_mask, 5) >= 2) & a.valid;
        a.neighborhood =
            distance(c.grid_mask == 0) <= std::max(2., .024 * cv::boundingRect(c.grid_mask).height);
        a.inverse = c.pose.inv(cv::DECOMP_SVD);
        a.silhouette = c.grid_mask.clone();
        if (!c.envelope.empty())
            a.silhouette |= c.envelope;
        a.crown = cv::Mat::zeros(c.depth.size(), CV_8U);
        a.jaw = a.crown.clone();
        a.measured = a.crown.clone();
    }
    for (int i = 0; i < view_count; ++i) {
        const auto &c = views[i];
        auto &a = state[i];
        const auto bound = cv::boundingRect(a.known);
        const double height = bound.height;
        const auto k = c.intrinsic.inv();
        const Nearest closest(a.known);
        std::vector<double> confidences;
        for (int y = bound.y; y < bound.br().y; ++y)
            for (int x = bound.x; x < bound.br().x; ++x)
                if (a.known.at<uchar>(y, x))
                    confidences.push_back(c.confidence.at<float>(y, x));
        const double median = quantile(std::move(confidences), .5);
        const double center = bound.x + (bound.width - 1) / 2.;
        for (int y = 0; y < c.depth.rows; ++y)
            for (int x = 0; x < c.depth.cols; ++x) {
                if (a.known.at<uchar>(y, x))
                    continue;
                const auto d = closest.distance.at<float>(y, x);
                const bool limited = c.limit.empty() || c.limit.at<uchar>(y, x);
                const bool upper = a.valid.at<uchar>(y, x) && limited && !c.grid_mask.at<uchar>(y, x) &&
                                   y < bound.y + .37 * height &&
                                   (c.envelope.empty() ? d <= std::max(3, cvRound(.026 * height))
                                                       : c.envelope.at<uchar>(y, x));
                const bool flank = i == 1   ? x > center
                                   : i == 2 ? x < center
                                            : std::abs(x - center) > .19 * (bound.width - 1);
                const int bottom = bound.br().y - 1;
                const bool matched = a.valid.at<uchar>(y, x) && limited && flank && y <= bottom - .028 * height;
                const bool face =
                    c.valid.at<uchar>(y, x) && c.face.at<uchar>(y, x) && y <= bottom + .028 * height;
                const double confidence = c.confidence.at<float>(y, x);
                bool lower = (matched || face) && y >= bound.y + .63 * height && d <= .045 * height &&
                             confidence >= .35 * median;
                if (!upper && !lower)
                    continue;
                const auto neighbor = closest.at(y, x);
                const double z = c.depth.at<float>(y, x), anchor = c.depth.at<float>(neighbor);
                if (z <= 0 || anchor <= 0)
                    continue;
                if (lower) {
                    const double step = 4. / std::max(d, 1.f);
                    const cv::Point n(
                        std::clamp(cvRound(neighbor.x + (neighbor.x - x) * step), 0, c.depth.cols - 1),
                        std::clamp(cvRound(neighbor.y + (neighbor.y - y) * step), 0, c.depth.rows - 1));
                    const auto slope = a.known.at<uchar>(n) ? (anchor - c.depth.at<float>(n)) / 4 : 0;
                    lower = std::abs(z - (anchor + slope * d)) <= .016 * anchor &&
                            std::abs(z - anchor) <= .04 * anchor;
                }
                const bool crown = upper && std::abs(z - anchor) <= .018 * anchor;
                if (!crown && !lower)
                    continue;
                const auto p = camera_point(a.inverse, k * cv::Vec3d(x, y, 1) * z);
                bool up = false, side = false, confirmed = false, conflict = false;
                for (int j = 0; j < view_count; ++j)
                    if (j != i) {
                        const auto &v = views[j];
                        const auto &b = state[j];
                        const auto local = camera_point(v.pose, p);
                        if (local[2] <= 0)
                            continue;
                        const auto q = pixel(v.intrinsic, local);
                        const cv::Point point(cvRound(q.x), cvRound(q.y));
                        if (!cv::Rect({}, v.depth.size()).contains(point))
                            continue;
                        const auto delta = local[2] - v.depth.at<float>(point), tolerance = .024 * local[2];
                        up |= b.interior.at<uchar>(point) && std::abs(delta) <= .022 * local[2];
                        const bool valid = b.valid.at<uchar>(point);
                        side |= valid && b.neighborhood.at<uchar>(point) && std::abs(delta) <= tolerance;
                        if (valid && v.grid_mask.at<uchar>(point)) {
                            confirmed |= delta >= -tolerance;
                            conflict |= delta < -tolerance;
                        }
                    }
                if (crown && up)
                    a.crown.at<uchar>(y, x) = 255;
                const bool measured = face && !conflict &&
                                      (confirmed || (c.face.at<uchar>(neighbor) && confidence >= .65 * median));
                if (lower && (measured || (matched && side))) {
                    a.jaw.at<uchar>(y, x) = 255;
                    if (measured)
                        a.measured.at<uchar>(y, x) = 255;
                }
            }
        const cv::Mat connected = propagate(a.known, a.known | a.jaw);
        a.jaw &= connected;
        a.measured &= a.jaw;
        a.silhouette |= a.measured;
    }
    return state;
}

struct WeightedPoint {
    cv::Vec3d position;
    double weight;
    bool protected_rim;
};
std::array<std::vector<WeightedPoint>, 3> backproject(const Captures &views,
                                                      const std::array<Evidence, 3> &evidence) {
    std::array<std::vector<WeightedPoint>, 3> output;
    std::array<cv::Mat, 3> signed_fields;
    for (int i = 0; i < view_count; ++i) {
        const auto &v = views[i];
        const auto &a = evidence[i];
        const cv::Mat keep = a.known | a.crown | a.jaw;
        cv::Mat support, depth = cv::Mat::zeros(v.depth.size(), CV_32F), z;
        keep.convertTo(support, CV_32F, 1. / 255);
        v.depth.copyTo(depth, keep);
        cv::divide(gauss(depth, .82), cv::max(gauss(support, .82), 1e-6), z);
        const auto edge = distance(v.grid_mask | a.measured, 5);
        const auto k = v.intrinsic.inv();
        const auto local = [&](int y, int x) { return k * cv::Vec3d(x, y, 1) * z.at<float>(y, x); };
        std::vector<double> confidence;
        for (int y = 0; y < keep.rows; ++y)
            for (int x = 0; x < keep.cols; ++x)
                if (keep.at<uchar>(y, x))
                    confidence.push_back(v.confidence.at<float>(y, x));
        const auto median = quantile(std::move(confidence), .5);
        for (int y = 0; y < keep.rows; ++y)
            for (int x = 0; x < keep.cols; ++x)
                if (keep.at<uchar>(y, x)) {
                    const auto p = local(y, x);
                    const auto dx = (local(y, std::min(x + 1, keep.cols - 1)) - local(y, std::max(x - 1, 0))) /
                                    (x == 0 || x + 1 == keep.cols ? 1 : 2);
                    const auto dy = (local(std::min(y + 1, keep.rows - 1), x) - local(std::max(y - 1, 0), x)) /
                                    (y == 0 || y + 1 == keep.rows ? 1 : 2);
                    const auto n = dx.cross(dy);
                    const auto cosine = std::abs(n.dot(p)) / std::max(1e-8, cv::norm(n) * cv::norm(p));
                    const auto edge_weight = .12 + .88 * fade(1, 6, edge.at<float>(y, x));
                    auto weight = edge_weight * std::clamp(v.confidence.at<float>(y, x) / median, .18, 2.) *
                                  std::pow(std::clamp(cosine, .14, 1.), 1.35);
                    const bool ear = v.ear.at<uchar>(y, x), protected_rim = ear || a.measured.at<uchar>(y, x);
                    if (ear)
                        weight = std::max(weight, .20);
                    output[i].push_back(
                        {camera_point(views[0].pose, camera_point(a.inverse, p)), weight, protected_rim});
                }
        signed_fields[i] = distance(a.silhouette, 5) - distance(a.silhouette == 0, 5);
    }
    std::vector<double> vertical;
    for (const auto &point : output[0])
        vertical.push_back(point.position[1]);
    const auto top = quantile(vertical, .02), bottom = quantile(std::move(vertical), .98);
    for (int i = 0; i < view_count; ++i) {
        std::size_t kept = 0;
        for (auto &p : output[i]) {
            const auto jaw = p.protected_rim ? 0. : fade(.67, .755, (p.position[1] - top) / (bottom - top));
            if (jaw > 0) {
                const auto world = camera_point(evidence[0].inverse, p.position);
                double clear = 1000;
                bool matched = false;
                for (int j = 0; j < view_count; ++j)
                    if (j != i) {
                        const auto &v = views[j];
                        const auto xyz = camera_point(v.pose, world);
                        const auto q = pixel(v.intrinsic, xyz);
                        const double margin = interpolated(signed_fields[j], q, -1000);
                        clear = std::min(clear, margin);
                        const cv::Point k(cvRound(q.x), cvRound(q.y));
                        if (margin >= 0 && cv::Rect({}, v.depth.size()).contains(k) &&
                            evidence[j].valid.at<uchar>(k))
                            matched |= std::abs(v.depth.at<float>(k) - xyz[2]) <= .035 * xyz[2];
                    }
                const double margin = 10 + (1 - jaw) * 135;
                if (clear < -(margin + (matched ? 15 * jaw : 0)))
                    continue;
                p.weight *= 1 - jaw * .76 * (1 - fade(-margin, 10 - margin, clear));
            }
            output[i][kept++] = p;
        }
        output[i].resize(kept);
    }
    return output;
}

struct Observation {
    double yaw, pitch, radius, weight;
};
struct Grid {
    cv::Mat radius, domain, observed;
};

cv::Mat crown_gaps(const cv::Mat &domain, const Extents &angles) {
    const int h = domain.rows, w = domain.cols;
    cv::Mat first(1, w, CV_64F, cv::Scalar(h));
    for (int x = 0; x < w; ++x)
        for (int y = 0; y < h; ++y)
            if (domain.at<uchar>(y, x)) {
                first.at<double>(0, x) = y;
                break;
            }
    cv::Mat envelope;
    cv::morphologyEx(first, envelope, cv::MORPH_OPEN, cv::Mat::ones(1, 2 * cvRound(.105 * w) + 1, CV_8U),
                     {-1, -1}, 1, cv::BORDER_REPLICATE);
    const double sigma = std::max(1., .019 * w);
    envelope = gauss(envelope, sigma, {2 * int(4 * sigma + .5) + 1, 1});
    const auto field = distance(domain == 0);
    cv::Mat added = cv::Mat::zeros(domain.size(), CV_8U);
    for (int x = 0; x < w; ++x) {
        const int start = int(first.at<double>(0, x));
        if (start == h)
            continue;
        const double lift = std::clamp(start - envelope.at<double>(0, x), 0., .105 * h) *
                            std::clamp((112 - std::abs(angles.yaw(x, w)) / radians) / 26, 0., 1.);
        for (int y = int(std::ceil(start - lift)); y < start; ++y)
            if (angles.pitch(y, h) < -.54 && field.at<float>(y, x) <= .075 * h)
                added.at<uchar>(y, x) = 255;
    }
    for (bool mirror : {false, true}) {
        cv::Mat end(h, 1, CV_64F, cv::Scalar(-1));
        for (int y = 0; y < h; ++y)
            for (int i = w - 1; i >= 0; --i)
                if (domain.at<uchar>(y, mirror ? w - 1 - i : i)) {
                    end.at<double>(y) = i;
                    break;
                }
        cv::morphologyEx(end, envelope, cv::MORPH_CLOSE, cv::Mat::ones(2 * cvRound(h * .058) + 1, 1, CV_8U),
                         {-1, -1}, 1, cv::BORDER_REPLICATE);
        const double blur = std::max(1., h * .012);
        envelope = gauss(envelope, blur, {1, 2 * int(4 * blur + .5) + 1});
        bool has_gap = false;
        for (int y = 4; y < h; ++y)
            if (angles.pitch(y, h) < -.56 && end.at<double>(y) > .80 * w &&
                envelope.at<double>(y) - end.at<double>(y) > .025 * w)
                has_gap = true;
        if (!has_gap)
            continue;
        for (int y = 4; y < h; ++y)
            if (angles.pitch(y, h) < -.56 && end.at<double>(y) > .80 * w) {
                const int p = int(end.at<double>(y));
                const int finish = std::min(w - 1, int(std::min(envelope.at<double>(y), p + .09 * w)));
                for (int i = p + 1; i <= finish; ++i) {
                    const int x = mirror ? w - 1 - i : i;
                    if (field.at<float>(y, x) <= .048 * h)
                        added.at<uchar>(y, x) = 255;
                }
            }
    }
    return added;
}

Grid fuse_grid(const std::array<std::vector<Observation>, 3> &samples, const Extents &angles, cv::Size size) {
    const int h = size.height, w = size.width;
    cv::Mat mass = cv::Mat::zeros(size, CV_64F), weighted = mass.clone();
    for (const auto &view : samples) {
        cv::Mat count = cv::Mat::zeros(size, CV_64F), weight = count.clone(), radius = count.clone();
        for (const auto &p : view) {
            const cv::Point q(cvRound((p.yaw - angles.left) / (angles.right - angles.left) * (w - 1)),
                              cvRound((p.pitch - angles.top) / (angles.bottom - angles.top) * (h - 1)));
            if (!cv::Rect({}, size).contains(q))
                continue;
            ++count.at<double>(q);
            weight.at<double>(q) += p.weight;
            radius.at<double>(q) += p.weight * p.radius;
        }
        const auto local_w = gauss(weight, 1.25), local_r = gauss(radius, 1.25), coverage = gauss(count, 1.25);
        const auto d = distance(count == 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (d.at<float>(y, x) < std::max(2.2, w / 240.)) {
                    const double fitted_weight = local_w.at<double>(y, x), n = coverage.at<double>(y, x);
                    const double strength = std::min(n, .85) * fitted_weight / std::max(n, 1e-12);
                    mass.at<double>(y, x) += strength;
                    weighted.at<double>(y, x) +=
                        strength * local_r.at<double>(y, x) / std::max(fitted_weight, 1e-12);
                }
    }
    cv::divide(weighted, cv::max(mass, 1e-12), weighted);
    const cv::Mat observed = mass > 1e-6, cross = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
    cv::Mat domain;
    cv::morphologyEx(observed, domain, cv::MORPH_CLOSE, cross, {-1, -1}, 3, cv::BORDER_CONSTANT, 0);
    domain = holes(largest(domain), .005 * w * h);
    cv::Mat seed;
    cv::morphologyEx(domain, seed, cv::MORPH_OPEN, cross, {-1, -1}, 4, cv::BORDER_CONSTANT, 0);
    const auto supported = propagate(seed, domain & (observed | seed));
    for (int y = 0; y < h; ++y)
        if (angles.pitch(y, h) > .30)
            supported.row(y).copyTo(domain.row(y));
    cv::Mat closed;
    cv::morphologyEx(domain, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * cvRound(.05 * w) + 1, 15}));
    cv::Mat gaps = closed & (domain == 0) & (distance(domain == 0) <= 14);
    for (int y = 0; y < h; ++y)
        if (angles.pitch(y, h) >= -.68)
            gaps.row(y).setTo(0);
    domain |= gaps;
    domain |= crown_gaps(domain, angles);
    const Nearest near(observed);
    cv::Mat populated(size, CV_64F);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            populated.at<double>(y, x) = weighted.at<double>(near.at(y, x));
    cv::Mat keep, seen, regular;
    domain.convertTo(keep, CV_64F, 1. / 255);
    observed.convertTo(seen, CV_64F, 1. / 255);
    cv::divide(gauss(populated.mul(keep), 2.25), cv::max(gauss(keep, 2.25), 1e-9), regular);
    cv::Mat smooth;
    cv::divide(gauss(weighted.mul(seen), 7), cv::max(gauss(seen, 7), 1e-9), smooth);
    gaps.convertTo(gaps, CV_64F, 1. / 255);
    const auto join = gauss(gaps, 2.5);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            auto &r = regular.at<double>(y, x);
            if (observed.at<uchar>(y, x))
                r = .24 * weighted.at<double>(y, x) + .76 * r;
            const double blend =
                std::min(1., 3 * join.at<double>(y, x)) * fade(0, 6, near.distance.at<float>(y, x));
            r += (smooth.at<double>(y, x) - r) * blend;
        }
    return {regular, domain, observed};
}

void fair_crown(Grid &grid, const Extents &angles, cv::Vec3d pivot, const Capture &front) {
    const int w = grid.domain.cols, h = grid.domain.rows;
    const double scale = h / 340.;
    std::vector<double> first(w, std::numeric_limits<double>::infinity()), central;
    for (int x = 0; x < w; ++x)
        for (int y = 0; y < h; ++y)
            if (grid.domain.at<uchar>(y, x)) {
                first[x] = angles.pitch(y, h);
                if (std::abs(angles.yaw(x, w)) < .55)
                    central.push_back(first[x]);
                break;
            }
    const double top = std::max(-86.5 * radians, quantile(std::move(central), .24) - .26);
    auto clipped = grid.domain.clone();
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const double a = angles.yaw(x, w), b = angles.pitch(y, h);
            const bool added = b >= top + .16 * std::pow(a / 1.65, 2) && b < first[x] && first[x] - b < .49 &&
                               first[x] < -.48 && std::abs(a) < 1.76;
            clipped.at<uchar>(y, x) =
                ((clipped.at<uchar>(y, x) || added) && std::abs(a) < radians * (130 - 42 * fade(.35, .95, -b)))
                    ? 255
                    : 0;
        }
    cv::Mat signed_mask = distance(clipped) - distance(clipped == 0);
    signed_mask.convertTo(signed_mask, CV_64F);
    const auto baseline = gauss(signed_mask, 2.5 * scale), upper = gauss(signed_mask, 7 * scale);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const double a = baseline.at<double>(y, x), b = upper.at<double>(y, x);
            clipped.at<uchar>(y, x) = a + fade(.48, .80, -angles.pitch(y, h)) * (b - a) > 0 ? 255 : 0;
        }
    const auto final = holes(largest(clipped), std::numeric_limits<double>::infinity());
    const Nearest nearest(grid.domain);
    cv::Mat filled(h, w, CV_64F);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            filled.at<double>(y, x) = grid.radius.at<double>(nearest.at(y, x));
    cv::Mat mask;
    final.convertTo(mask, CV_64F, 1. / 255);
    const cv::Mat weighted = filled.mul(mask);
    const auto smooth = [&](double sigma) {
        cv::Mat r;
        cv::divide(gauss(weighted, sigma * scale), cv::max(gauss(mask, sigma * scale), 1e-8), r);
        return r;
    };
    const auto regular = smooth(2.8), fine = smooth(.85), inside = distance(grid.domain);
    using Basis = cv::Vec<double, 6>;
    const auto basis = [](cv::Vec3d p) -> Basis {
        const auto x = p[0], z = p[2];
        return {1, x, z, x * x, x * z, z * z};
    };
    std::vector<Basis> samples;
    std::vector<double> targets;
    for (int y = 0; y < h && angles.pitch(y, h) < -.52; ++y)
        for (int x = 0; x < w; ++x) {
            if (std::abs(angles.yaw(x, w)) > 1.72 || !grid.observed.at<uchar>(y, x) ||
                inside.at<float>(y, x) <= 5 * scale)
                continue;
            samples.push_back(basis(direction(angles.yaw(x, w), angles.pitch(y, h))));
            targets.push_back(regular.at<double>(y, x));
        }
    const bool can_fit = samples.size() >= 50;
    Basis fitted{};
    double lo = 0, hi = 0;
    if (can_fit) {
        const double scale = .025 * quantile(targets, .5);
        lo = quantile(targets, .02);
        hi = quantile(targets, .98);
        for (int step = 0; step < 3; ++step) {
            cv::Matx<double, 6, 6> gram = cv::Matx<double, 6, 6>::zeros();
            Basis rhs{};
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto &a = samples[i];
                const auto error = (a.dot(fitted) - targets[i]) / scale;
                const double weight = step ? 1 / (1 + error * error) : 1;
                gram += weight * (a * a.t());
                rhs += weight * targets[i] * a;
            }
            if (!cv::solve(gram, rhs, fitted, cv::DECOMP_SVD))
                throw std::runtime_error("Cannot fit observed crown");
        }
    }
    std::vector<cv::Point2d> marks;
    for (auto p : front.landmarks)
        marks.push_back(pixel(front.frame, {p.x, p.y, 1}));
    std::vector<std::pair<cv::Point2d, cv::Point2d>> features;
    if (marks.size() == 68) {
        const double eye = .5 * (cv::norm(marks[36] - marks[39]) + cv::norm(marks[42] - marks[45]));
        for (auto pair : std::array<std::array<int, 2>, 4>{{{36, 42}, {42, 48}, {27, 36}, {48, 60}}}) {
            cv::Point2d sum{}, low(1e9, 1e9), high(-1e9, -1e9);
            for (int i = pair[0]; i < pair[1]; ++i) {
                const auto p = marks[i];
                sum += p;
                low.x = std::min(low.x, p.x);
                low.y = std::min(low.y, p.y);
                high.x = std::max(high.x, p.x);
                high.y = std::max(high.y, p.y);
            }
            features.emplace_back(sum / double(pair[1] - pair[0]),
                                  cv::Point2d(std::max(.25 * eye, .62 * (high.x - low.x)),
                                              std::max(.25 * eye, .62 * (high.y - low.y))));
        }
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (final.at<uchar>(y, x)) {
                const double yaw = angles.yaw(x, w), pitch = angles.pitch(y, h);
                const auto ray = direction(yaw, pitch);
                const auto uv = pixel(front.intrinsic, pivot + ray * filled.at<double>(y, x));
                double near = 1e9;
                for (const auto &[p, extent] : features)
                    near = std::min(near, std::hypot((uv.x - p.x) / extent.x, (uv.y - p.y) / extent.y));
                const auto roi = .82 * (1 - fade(.72, 1.97, near)) * (1 - fade(.68, 1.20, std::abs(yaw)));
                const auto ordinary = regular.at<double>(y, x);
                auto value = ordinary + roi * (fine.at<double>(y, x) - ordinary);
                if (can_fit)
                    value += fade(.47, .85, -pitch) * (std::clamp(basis(ray).dot(fitted), lo, hi) - value);
                grid.radius.at<double>(y, x) = value;
            }
    grid.domain = final;
}

Mesh triangulate(const Grid &grid, const Extents &angles, cv::Vec3d pivot, const Capture &front) {
    const int w = grid.domain.cols, h = grid.domain.rows;
    const auto inverse = front.pose.inv(cv::DECOMP_SVD);
    std::vector<bool> used(w * h, false);
    Mesh result;
    const auto test = [&](int a, int b, int c) {
        for (int id : {a, b, c})
            if (!grid.domain.at<uchar>(id / w, id % w))
                return;
        result.faces.emplace_back(a, b, c);
        used[a] = used[b] = used[c] = true;
    };
    for (int corner = 0; corner < 2; ++corner)
        for (int y = 0; y < h - 1; ++y)
            for (int x = 0; x < w - 1; ++x) {
                const int id = y * w + x;
                if (corner == 0)
                    test(id, id + w, id + 1);
                else
                    test(id + 1, id + w, id + w + 1);
            }
    std::vector<int> mapping(w * h, -1);
    for (int i = 0; i < w * h; ++i)
        if (used[i]) {
            const int x = i % w, y = i / w;
            mapping[i] = result.xyz.size();
            result.xyz.push_back(camera_point(inverse, pivot + direction(angles.yaw(x, w), angles.pitch(y, h)) *
                                                                   grid.radius.at<double>(y, x)));
            result.uv.emplace_back(.025 + .95 * x / (w - 1), .975 - .95 * y / (h - 1));
        }
    for (auto &f : result.faces)
        for (int i = 0; i < 3; ++i)
            f[i] = mapping[f[i]];
    if (result.faces.empty())
        throw std::runtime_error("Degenerate angular domain");
    return result;
}

std::size_t split_boundary_fans(Mesh &mesh) {
    const auto before = mesh.faces.size();
    for (int pass = 0; pass < 5; ++pass) {
        std::vector<std::vector<int>> incident(mesh.xyz.size());
        for (std::size_t i = 0; i < mesh.faces.size(); ++i)
            for (int j = 0; j < 3; ++j)
                incident[mesh.faces[i][j]].push_back(i);
        std::vector<bool> removed(mesh.faces.size());
        bool changed = false;
        for (std::size_t vertex = 0; vertex < incident.size(); ++vertex) {
            const auto &faces = incident[vertex];
            if (faces.size() < 2)
                continue;
            std::vector<int> group(faces.size(), -1), sizes;
            const auto adjacent = [&](int a, int b) {
                const auto p = mesh.faces[a], q = mesh.faces[b];
                for (int i : p.val)
                    if (i != int(vertex))
                        for (int j : q.val)
                            if (i == j)
                                return true;
                return false;
            };
            for (std::size_t i = 0; i < faces.size(); ++i) {
                if (group[i] >= 0)
                    continue;
                const int id = sizes.size();
                group[i] = id;
                std::vector<std::size_t> pending{i};
                int count = 0;
                while (!pending.empty()) {
                    const auto a = pending.back();
                    pending.pop_back();
                    ++count;
                    for (std::size_t b = 0; b < faces.size(); ++b)
                        if (group[b] < 0 && adjacent(faces[a], faces[b])) {
                            group[b] = id;
                            pending.push_back(b);
                        }
                }
                sizes.push_back(count);
            }
            if (sizes.size() == 1)
                continue;
            const auto main = std::max_element(sizes.begin(), sizes.end()) - sizes.begin();
            for (std::size_t j = 0; j < faces.size(); ++j)
                if (group[j] != main)
                    removed[faces[j]] = true;
            changed = true;
        }
        if (!changed)
            break;
        std::size_t kept = 0;
        for (std::size_t i = 0; i < mesh.faces.size(); ++i)
            if (!removed[i])
                mesh.faces[kept++] = mesh.faces[i];
        mesh.faces.resize(kept);
    }
    std::vector<int> component(mesh.xyz.size());
    std::iota(component.begin(), component.end(), 0);
    const auto root = [&](int i) {
        while (component[i] != i) {
            component[i] = component[component[i]];
            i = component[i];
        }
        return i;
    };
    for (auto f : mesh.faces) {
        component[root(f[1])] = root(f[0]);
        component[root(f[2])] = root(f[0]);
    }
    std::vector<std::size_t> sizes(component.size());
    for (auto f : mesh.faces)
        ++sizes[root(f[0])];
    const auto main = std::max_element(sizes.begin(), sizes.end()) - sizes.begin();
    mesh.faces.erase(
        std::remove_if(mesh.faces.begin(), mesh.faces.end(), [&](auto f) { return root(f[0]) != main; }),
        mesh.faces.end());
    if (mesh.faces.size() == before)
        return 0;
    std::vector<int> map(mesh.xyz.size(), -1);
    for (auto f : mesh.faces)
        for (int j = 0; j < 3; ++j)
            map[f[j]] = 0;
    int kept = 0;
    for (std::size_t j = 0; j < map.size(); ++j)
        if (map[j] >= 0) {
            map[j] = kept;
            mesh.xyz[kept] = mesh.xyz[j];
            mesh.uv[kept] = mesh.uv[j];
            ++kept;
        }
    mesh.xyz.resize(kept);
    mesh.uv.resize(kept);
    for (auto &f : mesh.faces)
        for (int j = 0; j < 3; ++j)
            f[j] = map[f[j]];
    return before - mesh.faces.size();
}
} // namespace

RadialSurface fuse_depth(const Captures &views, int target) {
    if (target < 10000 || target > 500000)
        throw std::invalid_argument("Target outside [10000,500000]");
    const auto evidence = find_fringe(views);
    const auto points = backproject(views, evidence);
    std::array<std::vector<double>, 3> coordinates;
    for (const auto &p : points[0])
        for (int i = 0; i < 3; ++i)
            coordinates[i].push_back(p.position[i]);
    const double x0 = quantile(coordinates[0], .02), x1 = quantile(coordinates[0], .98);
    const auto half_width = (x1 - x0) / 2;
    const cv::Vec3d pivot((x0 + x1) / 2, (quantile(coordinates[1], .02) + quantile(coordinates[1], .98)) / 2,
                          quantile(coordinates[2], .50) + .73 * half_width);
    std::array<std::vector<Observation>, 3> samples;
    std::vector<double> phi, theta;
    for (int i = 0; i < view_count; ++i) {
        const auto camera = camera_point(views[0].pose, camera_point(evidence[i].inverse, {0, 0, 0})) - pivot;
        const auto azimuth = std::atan2(camera[0], -camera[2]);
        for (const auto &p : points[i]) {
            const auto q = p.position - pivot;
            const auto radius = cv::norm(q);
            if (radius <= .2 * half_width || radius >= 2.8 * half_width)
                continue;
            const auto yaw = std::atan2(q[0], -q[2]), pitch = std::asin(std::clamp(q[1] / radius, -1., 1.));
            if (std::abs(yaw) >= 135 * radians || std::abs(pitch) >= 87 * radians)
                continue;
            auto weight = p.weight * std::exp(-.5 * std::pow((yaw - azimuth) / .85, 2));
            if (i == 0)
                weight *= 1 + 3.5 * std::exp(-std::pow(yaw / .72, 4));
            samples[i].push_back({yaw, pitch, radius, weight});
            phi.push_back(yaw);
            theta.push_back(pitch);
        }
    }
    const Extents window{quantile(phi, .00015) - .045, quantile(phi, .99985) + .045,
                         std::min(-87 * radians, quantile(theta, .00015) - .045),
                         quantile(theta, .99985) + .045};
    const double aspect = (window.right - window.left) / (window.bottom - window.top);
    int height = std::sqrt(target / .62 / aspect);
    RadialSurface out;
    for (int iteration = 0; iteration < 3; ++iteration) {
        const cv::Size dims(cvRound(aspect * height), height);
        auto grid = fuse_grid(samples, window, dims);
        fair_crown(grid, window, pivot, views[0]);
        out.mesh = triangulate(grid, window, pivot, views[0]);
        out.report["angular_grid_wh"] = {dims.width, dims.height};
        if (std::abs(double(out.mesh.xyz.size()) - target) < .008 * target)
            break;
        height = cvRound(height * std::sqrt(double(target) / out.mesh.xyz.size()));
    }
    for (int i = 0; i < view_count; ++i) {
        out.measured_jaw[i] = evidence[i].measured;
        out.report["samples"][names[i]] = points[i].size();
        out.report["recovered_crown_px"][names[i]] = cv::countNonZero(evidence[i].crown);
        out.report["recovered_jaw_px"][names[i]] = cv::countNonZero(evidence[i].jaw);
    }
    out.report["boundary_pinch_triangles_removed"] = split_boundary_fans(out.mesh);
    out.report["vertices"] = out.mesh.xyz.size();
    out.report["triangles"] = out.mesh.faces.size();
    out.report["stage"] = "Radial fusion before subject-specific geometric refinements";
    return out;
}
} // namespace face
