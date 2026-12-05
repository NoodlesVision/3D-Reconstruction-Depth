#include "refinement.hpp"
#include "atlas.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <unordered_map>

namespace face {
namespace {
using Params = std::vector<double>;
using Residual = std::function<Params(const Params &)>;
using Points = std::vector<cv::Point2d>;
using V3 = cv::Vec3d;
using Pose = cv::Matx44d;

cv::Matx33d linear(const Pose &p) {
    return {p(0, 0), p(0, 1), p(0, 2), p(1, 0), p(1, 1), p(1, 2), p(2, 0), p(2, 1), p(2, 2)};
}
Pose compose(const cv::Matx33d &rotation, V3 t) {
    Pose out = Pose::eye();
    for (int i = 0; i < 3; ++i) {
        out(i, 3) = t[i];
        for (int j = 0; j < 3; ++j)
            out(i, j) = rotation(i, j);
    }
    return out;
}
cv::Matx33d rotation(const double *p) {
    cv::Matx33d matrix;
    cv::Rodrigues(V3(p[0], p[1], p[2]), matrix);
    return matrix;
}
Pose perturb(const Pose &old, const double *p, V3 center) {
    const auto next = rotation(p) * linear(old);
    return compose(next, camera_point(old, center) + V3(p[3], p[4], p[5]) - next * center);
}

class BoundedFit final : public cv::LMSolver::Callback {
  public:
    BoundedFit(Residual function, Params limits, double scale)
        : objective(std::move(function)), bounds(std::move(limits)), loss(scale) {}
    Params bounded(const cv::Mat &m) const {
        Params result(bounds.size());
        for (std::size_t i = 0; i < bounds.size(); ++i)
            result[i] = bounds[i] * std::tanh(m.at<double>(i));
        return result;
    }
    bool compute(cv::InputArray input, cv::OutputArray residual, cv::OutputArray jacobian) const override {
        const auto variables = input.getMat();
        const auto evaluated = evaluate(variables);
        residual.create(evaluated.size(), 1, CV_64F);
        auto target = residual.getMat();
        std::copy(evaluated.begin(), evaluated.end(), target.ptr<double>());
        if (jacobian.needed()) {
            jacobian.create(evaluated.size(), variables.rows, CV_64F);
            auto j = jacobian.getMat();
            auto values = variables.clone();
            constexpr double epsilon = 2e-4;
            for (int column = 0; column < variables.rows; ++column) {
                values.at<double>(column) += epsilon;
                const auto step = evaluate(values);
                values.at<double>(column) = variables.at<double>(column);
                for (std::size_t row = 0; row < evaluated.size(); ++row)
                    j.at<double>(row, column) = (step[row] - evaluated[row]) / epsilon;
            }
        }
        return true;
    }

  private:
    Params evaluate(const cv::Mat &m) const {
        auto values = objective(bounded(m));
        for (double &e : values)
            e *= std::sqrt(2 / (std::hypot(1., e / loss) + 1.));
        return values;
    }
    Residual objective;
    Params bounds;
    double loss;
};

Params solve(const Residual &residual, const Params &bounds, double loss, int iterations, Params initial = {}) {
    cv::Mat p = cv::Mat::zeros(bounds.size(), 1, CV_64F);
    for (std::size_t i = 0; i < initial.size(); ++i)
        p.at<double>(i) = std::atanh(std::clamp(initial[i] / bounds[i], -.999, .999));
    auto fit = cv::makePtr<BoundedFit>(residual, bounds, loss);
    cv::LMSolver::create(fit, iterations, 1e-6)->run(p);
    if (!cv::checkRange(p))
        return {};
    return fit->bounded(p);
}

double sample(const cv::Mat &m, cv::Point2d q) {
    const auto x = std::clamp(q.x, 0., m.cols - 1.), y = std::clamp(q.y, 0., m.rows - 1.);
    const int a = std::min(int(x), m.cols - 2), b = std::min(int(y), m.rows - 2);
    const auto *u = m.ptr<float>(b), *v = m.ptr<float>(b + 1);
    return (1 - y + b) * ((1 - x + a) * u[a] + (x - a) * u[a + 1]) +
           (y - b) * ((1 - x + a) * v[a] + (x - a) * v[a + 1]);
}

double median(std::vector<double> v) {
    if (v.empty())
        throw std::runtime_error("Empty calibration evidence");
    const auto p = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), p, v.end());
    return v.size() % 2 ? *p : (*p + *std::max_element(v.begin(), p)) / 2;
}

V3 center(const std::vector<V3> &values) {
    V3 output;
    for (int i = 0; i < 3; ++i) {
        std::vector<double> x;
        x.reserve(values.size());
        for (auto p : values)
            x.push_back(p[i]);
        output[i] = median(std::move(x));
    }
    return output;
}

Points frame_landmarks(const Capture &c) {
    Points p;
    for (auto uv : c.landmarks)
        p.push_back(pixel(c.frame, {uv.x, uv.y, 1}));
    if (p.size() != 68)
        throw std::runtime_error("FAN 68 landmark observations are required");
    return p;
}
struct Observed {
    Points uv;
    std::vector<V3> xyz;
};
Observed observations(const Capture &c) {
    Observed out{frame_landmarks(c), {}};
    const auto k = c.intrinsic.inv();
    for (auto p : out.uv)
        out.xyz.push_back(k * V3(p.x, p.y, 1) * sample(c.depth, p));
    return out;
}

std::pair<std::vector<int>, std::vector<int>> landmark_ids(int view) {
    const int eye = view == 1 ? 42 : 36, other = view == 1 ? 39 : 42, brow = view == 1 ? 22 : 17;
    return {{eye, eye + 3, brow, brow + 3, 27, 30, 33, 48, 54, 51, other},
            {eye + 1, eye + 4, brow + 2, brow + 4, 28, 29, view == 1 ? 35 : 31, 52, 56, 57, 8}};
}

struct Anatomical {
    Pose pose;
    double scale = 1, angle = 0;
    std::array<double, 2> scores;
};
std::array<double, 2> errors(const Captures &views, const std::array<Observed, 3> &obs, int i,
                             const Pose &relative, double scale, const std::vector<int> &ids) {
    std::vector<double> a, b;
    const auto inv = relative.inv(cv::DECOMP_SVD);
    for (int j : ids) {
        a.push_back(cv::norm(pixel(views[i].intrinsic, camera_point(relative, obs[0].xyz[j])) - obs[i].uv[j]));
        b.push_back(
            cv::norm(pixel(views[0].intrinsic, camera_point(inv, scale * obs[i].xyz[j])) - obs[0].uv[j]));
    }
    return {median(std::move(a)), median(std::move(b))};
}

Anatomical fit_landmarks(const Captures &views, const std::array<Observed, 3> &obs, int i, const Pose &prior,
                         const std::vector<int> &train, const std::vector<int> &held, bool with_scale) {
    std::vector<V3> a, b;
    for (int j : train) {
        a.push_back(obs[0].xyz[j]);
        b.push_back(obs[i].xyz[j]);
    }
    const auto front = center(a), side = center(b);
    const auto width = std::abs(obs[0].xyz[16][0] - obs[0].xyz[0][0]);
    const auto unpack = [&](const Params &u) {
        const auto scale = with_scale ? std::exp(u[6]) : 1.;
        const auto r = rotation(u.data()) * linear(prior);
        return std::pair{compose(r, scale * side + width * V3(u[3], u[4], u[5]) - r * front), scale};
    };
    const Residual objective = [&](const Params &u) {
        const auto [pose, scale] = unpack(u);
        const auto inv = pose.inv(cv::DECOMP_SVD);
        Params r;
        for (int j : train) {
            const auto p = camera_point(pose, obs[0].xyz[j]);
            const auto q = pixel(views[i].intrinsic, p) - obs[i].uv[j];
            const auto v = pixel(views[0].intrinsic, camera_point(inv, scale * obs[i].xyz[j])) - obs[0].uv[j];
            r.insert(r.end(), {q.x, q.y, v.x, v.y,
                               .35 * (p[2] - scale * obs[i].xyz[j][2]) * views[i].intrinsic(0, 0) / side[2]});
        }
        for (std::size_t j = 0; j < u.size(); ++j)
            r.push_back(u[j] * (j < 3 ? 4 : j == 6 ? 8 : 1));
        return r;
    };
    auto bounds = Params{.9, .9, .9, 1.2, 1.2, 1.2};
    if (with_scale)
        bounds.push_back(.6);
    const auto u = solve(objective, bounds, 4, 100);
    if (u.empty())
        return {prior, 1, 100, errors(views, obs, i, prior, 1, held)};
    const auto [pose, scale] = unpack(u);
    return {pose, scale, cv::norm(V3(u[0], u[1], u[2])) * 180 / CV_PI,
            errors(views, obs, i, pose, scale, held)};
}

double max(const std::array<double, 2> &v) { return std::max(v[0], v[1]); }

using ShapeField = cv::Vec<double, 9>;
struct FaceShape {
    std::array<cv::Point2d, 3> group{};
    double eye;
    explicit FaceShape(const Points &points) {
        eye = .5 * (cv::norm(points[36] - points[39]) + cv::norm(points[42] - points[45]));
        if (eye < 5)
            throw std::runtime_error("Invalid landmark eye size");
        const std::array<std::pair<int, int>, 3> ranges{{{36, 42}, {42, 48}, {29, 36}}};
        for (int i = 0; i < 3; ++i) {
            const auto [start, end] = ranges[i];
            for (int j = start; j < end; ++j)
                group[i] += points[j];
            group[i] *= 1. / (end - start);
        }
    }
    ShapeField at(cv::Point2d p) const {
        ShapeField value;
        for (int i = 0; i < 3; ++i) {
            const auto local = (p - group[i]) / eye;
            const double w =
                1 -
                fade(.5, 1.35, std::hypot(local.x / (i == 2 ? 1.04 : 1.15), local.y / (i == 2 ? .90 : .84)));
            value[3 * i] = w;
            value[3 * i + 1] = w * local.x;
            value[3 * i + 2] = w * local.y;
        }
        return value;
    }
};

std::array<cv::Mat, 3> bands(const Capture &capture) {
    cv::Mat gray, resize;
    cv::cvtColor(capture.photo, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, resize, capture.depth.size(), 0, 0, cv::INTER_AREA);
    resize.convertTo(gray, CV_32F);
    std::array<cv::Mat, 3> out;
    int i = 0;
    for (double sigma : {3., 1.4, .7}) {
        cv::Mat fine, coarse, var;
        cv::GaussianBlur(gray, fine, {}, sigma);
        cv::GaussianBlur(gray, coarse, {}, 4 * sigma + 1);
        fine -= coarse;
        cv::GaussianBlur(fine.mul(fine), var, {}, 4 * sigma + 2);
        cv::sqrt(var + 5, var);
        cv::divide(fine, var, fine);
        out[i++] = cv::min(cv::max(fine, -3.), 3.);
    }
    return out;
}

cv::Mat landmark_hull(const Points &landmark, cv::Size size, int begin = 0, int end = 68) {
    std::vector<cv::Point> poly, convex;
    for (int i = begin; i < end; ++i)
        poly.emplace_back(cvRound(16 * landmark[i].x), cvRound(16 * landmark[i].y));
    cv::convexHull(poly, convex);
    cv::Mat mask = cv::Mat::zeros(size, CV_8U);
    cv::fillConvexPoly(mask, convex, 255, cv::LINE_8, 4);
    return mask;
}

struct Measurement {
    cv::Point2i xy;
    V3 xyz, ray;
    ShapeField fields;
    int group;
    bool holdout;
};
struct FitView {
    Pose prior;
    V3 pivot;
    std::vector<Measurement> points;
};

bool acceptable_mesh(const Mesh &mesh, const std::vector<V3> &candidate) {
    std::unordered_map<std::uint64_t, int> edges;
    for (auto f : mesh.faces) {
        for (int i = 0; i < 3; ++i) {
            const auto a = f[i], b = f[(i + 1) % 3];
            const auto key = (std::uint64_t(std::min(a, b)) << 32) | std::uint32_t(std::max(a, b));
            ++edges[key];
        }
        const auto old = (mesh.xyz[f[1]] - mesh.xyz[f[0]]).cross(mesh.xyz[f[2]] - mesh.xyz[f[0]]);
        const auto next = (candidate[f[1]] - candidate[f[0]]).cross(candidate[f[2]] - candidate[f[0]]);
        const auto a = cv::norm(old), b = cv::norm(next);
        if (!std::isfinite(a) || !std::isfinite(b) || a <= 0 || b < .2 * a || b > 3 * a ||
            next.dot(old) < .1 * a * b)
            return false;
    }
    for (const auto &[key, count] : edges) {
        const auto i = key >> 32, j = key & 0xffffffff;
        if (count > 2 || (count == 1 && (mesh.xyz[i] != candidate[i] || mesh.xyz[j] != candidate[j])))
            return false;
        const auto baseline = cv::norm(mesh.xyz[i] - mesh.xyz[j]),
                   revised = cv::norm(candidate[i] - candidate[j]);
        if (revised < .4 * baseline || revised > 2.5 * baseline)
            return false;
    }
    return true;
}

struct Correlation {
    double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    int n = 0;
    void add(double a, double b) {
        x += a;
        y += b;
        xx += a * a;
        xy += a * b;
        yy += b * b;
        ++n;
    }
    double value() const {
        const double a = xx - x * x / n, b = yy - y * y / n;
        if (n == 0 || std::min(a, b) < .0025 * n)
            return -2;
        return (xy - x * y / n) / std::sqrt(a * b);
    }
};
} // namespace

Json register_anatomy(Captures &views) {
    const std::array<Observed, 3> obs{observations(views[0]), observations(views[1]), observations(views[2])};
    const int side = std::max(views[0].depth.cols, views[0].depth.rows);
    const auto reference = views[0].pose.inv(cv::DECOMP_SVD);
    const std::vector<int> screen{27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45, 48, 51, 54, 57, 62, 66};
    std::array<double, 3> entry{};
    for (int i = 1; i < 3; ++i)
        entry[i] = errors(views, obs, i, views[i].pose * reference, 1, screen)[0];
    const bool global = std::max(entry[1], entry[2]) > .05 * side;
    Json report;
    for (int i = 1; i < 3; ++i) {
        const auto prior = views[i].pose * reference;
        const int eye = i == 1 ? 42 : 36;
        const std::vector<int> lids{eye + 1, eye + 2, eye + 4, eye + 5}, nose{28, 29, i == 1 ? 35 : 31};
        const auto eye_before = errors(views, obs, i, prior, 1, lids),
                   nose_before = errors(views, obs, i, prior, 1, nose);
        auto &result = report[names[i]];
        result = {{"applied", false}, {"screen_median_px", entry[i]}};
        if (!global && std::max(max(eye_before), max(nose_before)) <= .018 * side)
            continue;
        const auto [train, held] = landmark_ids(i);
        const auto before = errors(views, obs, i, prior, 1, held);
        auto best = fit_landmarks(views, obs, i, prior, train, held, false);
        if (max(best.scores) > .025 * side) {
            const auto alternative = fit_landmarks(views, obs, i, prior, train, held, true);
            if (max(alternative.scores) < .8 * max(best.scores) && alternative.scale >= .75 &&
                alternative.scale <= 1.35 && alternative.angle <= 25)
                best = alternative;
        }
        bool accepted = best.scores[0] < .8 * before[0] && best.scores[1] < .8 * before[1] &&
                        max(best.scores) <= .028 * side && best.angle <= 25;
        if (accepted && !global) {
            accepted = max(errors(views, obs, i, best.pose, best.scale, lids)) < max(eye_before) &&
                       max(errors(views, obs, i, best.pose, best.scale, nose)) < max(nose_before);
        }
        result.update({{"applied", accepted},
                       {"held_out_before", before},
                       {"held_out_candidate", best.scores},
                       {"angle_degrees", best.angle},
                       {"scale", accepted ? best.scale : 1.}});
        if (accepted) {
            views[i].pose = best.pose * views[0].pose;
            views[i].depth *= best.scale;
        }
    }
    return report;
}

Json refine_surface(Mesh &mesh, Captures &views) {
    const auto landmarks = frame_landmarks(views[0]);
    const FaceShape shape(landmarks);
    const auto inv = views[0].pose.inv(cv::DECOMP_SVD);
    const auto ray_matrix = views[0].intrinsic.inv();
    std::array<cv::Mat, 3> depths;
    std::array<std::array<cv::Mat, 3>, 3> signal;
    for (int i = 0; i < 3; ++i) {
        depths[i] = mesh_depth(mesh, views[i]);
        signal[i] = bands(views[i]);
    }
    const auto use = landmark_hull(landmarks, depths[0].size());
    std::array<FitView, 2> fits;
    std::mt19937 random(741);
    for (int side = 0; side < 2; ++side) {
        auto &target = fits[side];
        const auto &camera = views[side + 1];
        target.prior = camera.pose * inv;
        const int eye = side == 0 ? 42 : 36, far = side == 0 ? 0 : 3, sign = side == 0 ? 1 : -1;
        cv::Mat eye_distance;
        cv::distanceTransform(landmark_hull(landmarks, depths[0].size(), eye, eye + 6) == 0, eye_distance,
                              cv::DIST_L2, 5);
        const double eye_radius = .27 * cv::norm(landmarks[eye + 3] - landmarks[eye]);
        std::array<std::vector<Measurement>, 3> candidates;
        for (int y = 0; y < use.rows; ++y)
            for (int x = 0; x < use.cols; ++x) {
                const auto depth = depths[0].at<float>(y, x);
                if (!use.at<uchar>(y, x) || !std::isfinite(depth))
                    continue;
                const auto field = shape.at({double(x), double(y)});
                if (field[far] >= .6)
                    continue;
                const auto ray = ray_matrix * V3(x, y, 1), p = ray * depth;
                const auto q = camera_point(target.prior, p);
                const auto px = pixel(camera.intrinsic, q);
                if (px.x <= 6 || px.y <= 6 || px.x >= camera.depth.cols - 7 || px.y >= camera.depth.rows - 7)
                    continue;
                const auto z = depths[side + 1].at<float>(cvRound(px.y), cvRound(px.x));
                if (std::abs(q[2] - z) >= .003 * q[2])
                    continue;
                const int g = eye_distance.at<float>(y, x) < eye_radius             ? 1
                              : field[6] > .82 && (x - landmarks[30].x) * sign > -6 ? 2
                                                                                    : 0;
                candidates[g].push_back({{x, y}, p, ray, field, g, (x / 14 + 2 * (y / 14)) % 4 == 0});
            }
        std::vector<V3> points;
        for (int g = 0; g < 3; ++g) {
            auto &values = candidates[g];
            std::shuffle(values.begin(), values.end(), random);
            values.resize(std::min(values.size(), std::size_t(g == 0 ? 2200 : 2400)));
            const auto held =
                std::count_if(values.begin(), values.end(), [](const auto &x) { return x.holdout; });
            if (held < 50 || values.size() - held < 50)
                return {{"applied", false}, {"reason", "Insufficient held-out photo features"}};
            for (const auto &a : values) {
                target.points.push_back(a);
                points.push_back(a.xyz);
            }
        }
        target.pivot = center(points);
    }
    Params limits{.10, .10,  .10,  .028, .028, .05,  .10,  .10,  .10,  .028, .028,
                  .05, .020, .024, .024, .020, .024, .024, .020, .024, .024};
    Params parameters(limits.size());
    const auto delta = [](const ShapeField &feature, const Params &p) {
        return std::inner_product(feature.val, feature.val + 9, p.begin() + 12, 0.);
    };
    for (int stage = 0; stage < 3; ++stage) {
        const Residual loss = [&](const Params &p) {
            Params result;
            for (int i = 0; i < 2; ++i) {
                const auto pose = perturb(fits[i].prior, p.data() + 6 * i, fits[i].pivot);
                for (const auto &m : fits[i].points)
                    if (!m.holdout) {
                        const auto uv = pixel(views[i + 1].intrinsic,
                                              camera_point(pose, m.xyz + m.ray * delta(m.fields, p)));
                        const auto intensity = sample(signal[i + 1][stage], uv);
                        const double amount = m.group == 0 ? .65 : m.group == 1 ? 2.4 : 1.;
                        result.push_back((intensity - signal[0][stage].at<float>(m.xy)) * amount);
                    }
            }
            for (std::size_t i = 0; i < p.size(); ++i)
                result.push_back(1.7 * p[i] / limits[i]);
            return result;
        };
        parameters = solve(loss, limits, 1.5, 57, parameters);
        if (parameters.empty())
            return {{"applied", false}, {"reason", "Nonfinite photometric solve"}};
    }
    Json audit{{"applied", false}};
    std::array<Pose, 2> correction;
    std::array<double, 6> gains;
    for (int i = 0; i < 2; ++i) {
        correction[i] = perturb(fits[i].prior, parameters.data() + 6 * i, fits[i].pivot);
        const auto &camera = views[i + 1];
        std::array<std::array<Correlation, 2>, 3> scores;
        for (const auto &m : fits[i].points)
            if (m.holdout) {
                const auto ref = signal[0][2].at<float>(m.xy);
                const auto a = pixel(camera.intrinsic, camera_point(fits[i].prior, m.xyz));
                const auto b = pixel(camera.intrinsic,
                                     camera_point(correction[i], m.xyz + m.ray * delta(m.fields, parameters)));
                scores[m.group][0].add(ref, sample(signal[i + 1][2], a));
                scores[m.group][1].add(ref, sample(signal[i + 1][2], b));
            }
        for (int j = 0; j < 3; ++j) {
            const double a = scores[j][0].value(), b = scores[j][1].value();
            if (std::min(a, b) < -1)
                return {{"applied", false}, {"reason", "Feature has insufficient intensity variance"}};
            gains[3 * i + j] = b - a;
            audit["correlation"][names[i + 1]].push_back({a, b});
        }
    }
    if (*std::min_element(gains.begin(), gains.end()) < -.025 ||
        std::accumulate(gains.begin(), gains.end(), 0.) < .30 ||
        std::min(gains[1] + gains[2], gains[4] + gains[5]) < .05) {
        audit["reason"] = "Held-out photo features did not improve";
        return audit;
    }
    std::vector<double> z;
    for (const auto &fit : fits)
        for (const auto &m : fit.points)
            if (std::max({m.fields[0], m.fields[3], m.fields[6]}) > .05)
                z.push_back(m.xyz[2]);
    if (z.empty())
        return audit;
    std::sort(z.begin(), z.end());
    const double rear = z[int(.999 * (z.size() - 1))], falloff = .12 * z[z.size() / 2];
    auto next = mesh.xyz;
    for (std::size_t i = 0; i < next.size(); ++i) {
        const auto p = camera_point(views[0].pose, next[i]);
        const auto xy = pixel(views[0].intrinsic, p);
        const auto offset = delta(shape.at(xy), parameters) * (1 - fade(rear, rear + falloff, p[2]));
        if (offset != 0 && p[2] > 0)
            next[i] += linear(inv) * p * (offset / p[2]);
    }
    if (!acceptable_mesh(mesh, next)) {
        audit["reason"] = "Candidate changed the open rim or local face quality";
        return audit;
    }
    mesh.xyz = std::move(next);
    for (int i = 0; i < 2; ++i)
        views[i + 1].pose = correction[i] * views[0].pose;
    audit["applied"] = true;
    return audit;
}

namespace {
using Correspondence = std::pair<cv::Point2f, cv::Point2f>;
std::vector<Correspondence> reciprocal(const cv::Mat &left, const cv::Mat &right, const cv::Mat &overlap) {
    const double scale = std::max(left.rows, left.cols) / 1024.;
    cv::Mat distance;
    cv::distanceTransform(overlap, distance, cv::DIST_L2, 5);
    const cv::Mat safe = distance > 8 * scale;
    if (cv::countNonZero(safe) < 1500)
        return {};
    const auto signal = [&](const cv::Mat &im) {
        cv::Mat gray, context, noise, out;
        cv::cvtColor(im, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, context, {}, 5 * scale);
        gray -= context;
        cv::GaussianBlur(gray.mul(gray), noise, {}, 7 * scale);
        cv::sqrt(noise + 9, noise);
        cv::divide(gray, noise, context, 39);
        context += 128;
        context.setTo(128, overlap == 0);
        context.convertTo(out, CV_8U);
        return out;
    };
    const auto a = signal(left), b = signal(right);
    std::vector<cv::Point2f> seeds, next, back;
    cv::goodFeaturesToTrack(a, seeds, 4200, .009, std::max(4., 7 * scale), safe, 5);
    if (seeds.size() < 32)
        return {};
    std::vector<uchar> take, returned;
    std::vector<float> error;
    const cv::TermCriteria rule(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 28, .015);
    cv::calcOpticalFlowPyrLK(a, b, seeds, next, take, error, {21, 21}, 3, rule);
    cv::calcOpticalFlowPyrLK(b, a, next, back, returned, error, {21, 21}, 3, rule);
    std::vector<Correspondence> matches;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        if (!take[i] || !returned[i] || cv::norm(back[i] - seeds[i]) >= 1.15 * scale ||
            cv::norm(next[i] - seeds[i]) >= 32 * scale)
            continue;
        const auto p = next[i];
        const cv::Point j(cvRound(p.x), cvRound(p.y));
        if (!cv::Rect({}, safe.size()).contains(j) || !safe.at<uchar>(j))
            continue;
        cv::Mat x, y;
        cv::getRectSubPix(a, {13, 13}, seeds[i], x, CV_32F);
        cv::getRectSubPix(b, {13, 13}, next[i], y, CV_32F);
        x -= cv::mean(x)[0];
        y -= cv::mean(y)[0];
        if (x.dot(y) > .72 * cv::norm(x) * cv::norm(y))
            matches.emplace_back(seeds[i], next[i]);
    }
    return matches;
}

struct PhotoMatch {
    V3 xyz;
    cv::Point2d target, reference;
    bool held;
    double priority;
};
double percentile(std::vector<double> data, double q) {
    const double p = q * (data.size() - 1);
    const auto x = data.begin() + int(p);
    std::nth_element(data.begin(), x, data.end());
    return int(p) == p ? *x : *x + (p - int(p)) * (*std::min_element(x + 1, data.end()) - *x);
}

Json bind_camera(Capture &side, const Capture &front, const Mesh &mesh, const cv::Mat &front_depth, int index) {
    const auto lm = frame_landmarks(front), lm_side = frame_landmarks(side);
    const auto face = landmark_hull(lm, front.depth.size()),
               side_face = landmark_hull(lm_side, side.depth.size());
    const auto depth = mesh_depth(mesh, side);
    const auto prior = side.pose * front.pose.inv(cv::DECOMP_SVD);
    const auto k = front.intrinsic.inv();
    cv::Mat samples(front.depth.size(), CV_32FC2, cv::Scalar(-1, -1));
    cv::Mat overlap = cv::Mat::zeros(front.depth.size(), CV_8U);
    cv::Mat front_color, side_color, warped;
    cv::resize(front.photo, front_color, front.depth.size(), 0, 0, cv::INTER_AREA);
    cv::resize(side.photo, side_color, side.depth.size(), 0, 0, cv::INTER_AREA);
    front_color.convertTo(front_color, CV_32FC3);
    side_color.convertTo(side_color, CV_32FC3);
    for (int y = 0; y < face.rows; ++y)
        for (int x = 0; x < face.cols; ++x) {
            const double z = front_depth.at<float>(y, x);
            if (!face.at<uchar>(y, x) || !std::isfinite(z))
                continue;
            const auto p = camera_point(prior, k * V3(x, y, 1) * z);
            const auto xy = pixel(side.intrinsic, p);
            const cv::Point q(cvRound(xy.x), cvRound(xy.y));
            if (q.x <= 0 || q.y <= 0 || q.x >= depth.cols - 1 || q.y >= depth.rows - 1 ||
                !side_face.at<uchar>(q) || std::abs(depth.at<float>(q) - p[2]) >= .004 * p[2])
                continue;
            overlap.at<uchar>(y, x) = 255;
            samples.at<cv::Vec2f>(y, x) = {float(xy.x), float(xy.y)};
        }
    cv::remap(side_color, warped, samples, {}, cv::INTER_LINEAR);
    std::vector<cv::Mat> map;
    cv::split(samples, map);
    const auto good = reciprocal(front_color, warped, overlap);
    std::vector<PhotoMatch> pairs, anchors;
    std::vector<V3> geometry;
    std::vector<cv::Point2f> held;
    double y_min = 1e9, y_max = -1e9;
    for (auto p : lm) {
        y_min = std::min(y_min, p.y);
        y_max = std::max(y_max, p.y);
    }
    for (const auto &[a, b] : good) {
        const double z = sample(front_depth, a);
        if (!std::isfinite(z))
            continue;
        const bool check = (int(a.x) / 23 + 2 * (int(a.y) / 23)) % 5 == 0;
        const V3 p = k * V3(a.x, a.y, 1) * z;
        const cv::Point2d target(sample(map[0], b), sample(map[1], b));
        if (target.x < 0 || target.y < 0)
            continue;
        bool feature = false;
        for (int i = 17; i < 68; ++i)
            if (cv::norm(cv::Point2d(a) - lm[i]) < .09 * (y_max - y_min))
                feature = true;
        pairs.push_back({p, target, a, check, feature ? 1.6 : 1.});
        geometry.push_back(p);
        if (check)
            held.push_back(a);
    }
    for (int i : landmark_ids(index).second) {
        const auto xy = lm[i];
        const auto z = sample(front_depth, xy);
        if (!std::isfinite(z))
            continue;
        anchors.push_back({k * V3(xy.x, xy.y, 1) * z, lm_side[i], xy, false, 1});
    }
    const auto roi = cv::boundingRect(held), extent = cv::boundingRect(landmark_hull(lm, face.size()));
    Json audit{{"applied", false},
               {"training_matches", pairs.size() - held.size()},
               {"held_out_matches", held.size()}};
    if (pairs.size() - held.size() < 45 || held.size() < 12 || roi.width < .33 * extent.width ||
        roi.height < .33 * extent.height || anchors.size() < 5)
        return audit;
    const auto pivot = center(geometry);
    const auto error = [&](const Pose &p, const std::vector<PhotoMatch> &use, bool hold) {
        std::vector<double> r;
        for (const auto &m : use)
            if (hold == m.held)
                r.push_back(cv::norm(pixel(side.intrinsic, camera_point(p, m.xyz)) - m.target));
        return r;
    };
    const auto baseline = error(prior, pairs, true);
    const double median_before = percentile(baseline, .50), p90_before = percentile(baseline, .90);
    const double landmark_before = median(error(prior, anchors, false));
    audit["held_out_before"] = {median_before, p90_before};
    auto best = prior;
    double lowest = std::numeric_limits<double>::infinity();
    for (bool rigid : {false, true}) {
        const Params bounds = rigid ? Params{.094, .094, .094, .025, .025, .048} : Params{.025, .025, .048};
        const auto pose = [&](const Params &u, double factor) {
            Params delta(6);
            for (std::size_t i = 0; i < u.size(); ++i)
                delta[i + (rigid ? 0 : 3)] = factor * u[i];
            return perturb(prior, delta.data(), pivot);
        };
        const Residual residual = [&](const Params &u) {
            const auto p = pose(u, 1);
            Params r;
            for (const auto &m : pairs)
                if (!m.held) {
                    const auto q = (pixel(side.intrinsic, camera_point(p, m.xyz)) - m.target) * m.priority;
                    r.push_back(q.x);
                    r.push_back(q.y);
                }
            for (std::size_t i = 0; i < u.size(); ++i)
                r.push_back(4 * u[i] / bounds[i]);
            return r;
        };
        const auto u = solve(residual, bounds, 2, 40);
        if (u.empty())
            continue;
        for (double factor : {1., .72}) {
            if (rigid && factor * cv::norm(V3(u[0], u[1], u[2])) > .105)
                continue;
            const auto p = pose(u, factor);
            const auto e = error(p, pairs, true);
            const double v = percentile(e, .50), tail = percentile(e, .90),
                         anchor = median(error(p, anchors, false));
            if (v >= .82 * median_before || tail >= .94 * p90_before || median_before - v < .65 ||
                anchor > landmark_before + .25)
                continue;
            if (v + .30 * tail >= .90 * lowest)
                continue;
            best = p;
            lowest = v + .30 * tail;
            audit["applied"] = true;
            audit["held_out_after"] = {v, tail};
            audit["independent_landmark_median"] = {landmark_before, anchor};
        }
    }
    if (audit.at("applied").get<bool>())
        side.pose = best * front.pose;
    return audit;
}
} // namespace

Json bind_photos(const Mesh &mesh, Captures &views) {
    const auto front_depth = mesh_depth(mesh, views[0]);
    Json result;
    for (int i = 1; i < 3; ++i)
        result[names[i]] = bind_camera(views[i], views[0], mesh, front_depth, i);
    return result;
}
} // namespace face
