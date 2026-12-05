"""Fuse a three-view depth triplet into one observed radial head surface."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from head_depth_boundary import crown_depth_fringe, crown_edge_gaps
from reconstruction_kernels import backproject_head, make_mesh, radial_bins, radial_samples, smoothstep


VIEWS = ("F", "L", "R")


def frame_polygon(points, source_size, reference_size, transform):
    native = (np.asarray(points) + .5) * source_size / reference_size - .5
    return native @ transform[:2, :2].T + transform[:2, 2]


def polygon_mask(points, shape):
    return cv2.fillPoly(np.zeros(shape, dtype=np.uint8), [np.rint(points).astype(np.int32)], 1)


def head_samples(depth_dir, outlines, silhouette_margin, refine_crown_edge, ear_masks=None):
    cameras, positions, reliability = {}, {}, {}
    silhouette, frames = {}, {}
    reference_size = np.array([outlines["reference_width"], outlines["reference_height"]])
    with np.load(depth_dir / "F.npz", allow_pickle=False) as f:
        front = f["world_to_camera"]
    for view in VIEWS:
        with np.load(depth_dir / f"{view}.npz", allow_pickle=False) as archive:
            depth, conf = archive["depth"], archive["confidence"]
            valid = archive["valid"] & np.isfinite(depth) & (depth > 0) & np.isfinite(conf) & (conf > 0)
            intrinsics = archive["intrinsics"]
            world_to_camera = archive["world_to_camera"]
            source_size = np.array([int(archive["native_width"]), int(archive["native_height"])])
            frame = archive["native_to_frame"]
        h, w = depth.shape
        outline = frame_polygon(outlines["polygons"][view], source_size, reference_size, frame)
        mask = polygon_mask(outline, depth.shape)
        depth_poly = outlines.get("depth_polygons", {}).get(view) if refine_crown_edge else None
        depth_envelope = None
        if depth_poly is not None:
            bounds = frame_polygon(depth_poly, source_size, reference_size, frame)
            depth_envelope = polygon_mask(bounds, depth.shape)
        limit = outlines.get("capture_limits", {}).get(view)
        capture_limit = None
        if limit is not None:
            bounds = frame_polygon(limit, source_size, reference_size, frame)
            capture_limit = polygon_mask(bounds, depth.shape)
            if depth_envelope is not None:
                valid &= capture_limit > 0
        if not np.any(valid & (mask > 0)):
            raise ValueError(f"No depth samples inside the head outline for {view}")
        frames[view] = {"depth": depth, "confidence": conf, "valid": valid, "mask": mask,
                        "intrinsics": intrinsics, "world_to_camera": world_to_camera, "capture_limit": capture_limit,
                        "depth_envelope": depth_envelope}
        center = -world_to_camera[:3, :3].T @ world_to_camera[:3, 3]
        front_center = center @ front[:3, :3].T + front[:3, 3]
        cameras[view] = {
            "world_to_camera": world_to_camera.tolist(),
            "intrinsics": intrinsics.tolist(),
            "frame_size_wh": [w, h],
            "native_size_wh": source_size.tolist(),
            "frame_from_native": frame.tolist(),
            "center_in_front": front_center.tolist(),
        }
        if depth_envelope is not None:
            silhouette[view] = mask | depth_envelope
            continue
        silhouette[view] = mask.copy()
        # A camera-side cradle occludes a narrow section of the crown. Only
        # for cross-view outline testing, bridge that top contour indentation.
        top = int(.265 * h)
        top_contour = np.rint(outline[outline[:, 1] < top + .035 * h]).astype(np.int32)
        if len(top_contour) >= 3:
            hull = np.zeros_like(mask)
            cv2.fillConvexPoly(hull, cv2.convexHull(top_contour), 1)
            silhouette[view][:top] |= hull[:top]

    recovered = crown_depth_fringe(frames) if refine_crown_edge else {}
    protected = {}
    for view, frame in frames.items():
        depth, conf, mask = frame["depth"], frame["confidence"], frame["mask"]
        valid = frame["valid"] & (mask > 0)
        if refine_crown_edge:
            valid |= recovered[view]
        intrinsics, world_to_camera = frame["intrinsics"], frame["world_to_camera"]
        edge_distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        # Lightly filter sensor-grid variation, avoiding blur between depths
        # across the annotated silhouette.
        support = ndimage.gaussian_filter(valid.astype(np.float32), .82)
        numerator = ndimage.gaussian_filter(np.where(valid, depth, 0), .82)
        depth = numerator / np.maximum(support, 1e-6)
        positions[view], reliability[view] = backproject_head(
            depth, valid, conf, edge_distance, np.linalg.inv(intrinsics), world_to_camera, front)
        if ear_masks is not None and view in ear_masks:
            ear = cv2.resize(ear_masks[view], depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
            protected[view] = ear[valid] > 0
            reliability[view][protected[view]] = np.maximum(reliability[view][protected[view]], .20)
    if silhouette_margin:
        positions, reliability = constrain_samples(front, cameras, silhouette, positions, reliability,
                                                   silhouette_margin, protected)
    return front, cameras, positions, reliability, {v: int(m.sum()) for v, m in recovered.items()}


def constrain_samples(front, cameras, masks, positions, reliability, margin, protected=None):
    fields = {
        view: cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        for view, mask in masks.items()
    }
    upper_y, lower_y = np.quantile(positions["F"][:, 1], [.02, .98])
    for source in VIEWS:
        xyz = (positions[source] - front[:3, 3]) @ front[:3, :3]
        height_fraction = (positions[source][:, 1] - upper_y) / (lower_y - upper_y)
        # Most disagreements to remove are below the two ear lobes. Side-only
        # ear rims and the crown are valid even when another view is occluded.
        jaw = smoothstep((height_fraction - .67) / .085)
        if protected and source in protected:
            jaw[protected[source]] = 0
        lower_mask = jaw > 0
        clear = np.full(len(xyz), np.inf, dtype=np.float32)
        for view in VIEWS:
            if view == source:
                continue
            pose = np.asarray(cameras[view]["world_to_camera"])
            matrix = np.asarray(cameras[view]["intrinsics"])
            local = xyz @ pose[:3, :3].T + pose[:3, 3]
            project = local @ matrix.T
            xy = project[:, :2] / np.maximum(project[:, 2:], 1e-7)
            # OpenCV remap accepts at most 32766 points per raster axis.
            for start in range(0, len(xyz), 16000):
                end = min(start + 16000, len(xyz))
                x, y = xy[start:end].astype(np.float32).T
                signed = cv2.remap(
                    fields[view], x[None], y[None], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-1000,
                )[0]
                clear[start:end] = np.minimum(clear[start:end], signed)
        effective_margin = margin + (1 - jaw) * 135
        keep = ~lower_mask | (clear >= -effective_margin)
        positions[source] = positions[source][keep]
        taper = smoothstep((clear + effective_margin) / margin)
        reliability[source] = reliability[source][keep] * (1 - jaw[keep] * .76 * (1 - taper[keep]))
    return positions, reliability


def radial_observations(cameras, points, weights, depth_offset):
    low, median, high = np.quantile(points["F"], [.02, .5, .98], axis=0)
    half_width = (high[0] - low[0]) / 2
    pivot = np.array([(high[0] + low[0]) / 2, (high[1] + low[1]) / 2, median[2] + depth_offset * half_width])
    observations = {}
    for view in VIEWS:
        observations[view] = radial_samples(points[view], weights[view], pivot,
                                            np.asarray(cameras[view]["center_in_front"]), half_width, view == "F")
    return pivot, observations


def radius_map(observations, lower, upper, height, width, clean_boundary, refine_crown_edge):
    cutoff = max(2.2, width / 240)
    shape = height, width
    grid_weights, grid_radii, counts = [], [], []
    for view in VIEWS:
        angles, radii, quality = observations[view]
        raw, w, r = radial_bins(angles, radii, quality, lower, upper, width, height)
        distance = ndimage.distance_transform_edt(raw == 0)
        local_w = ndimage.gaussian_filter(w, 1.25)
        local_r = ndimage.gaussian_filter(r, 1.25) / np.maximum(local_w, 1e-12)
        coverage = ndimage.gaussian_filter(raw.astype(np.float64), 1.25)
        strength = np.minimum(coverage, .85) * local_w / np.maximum(coverage, 1e-12)
        available = distance < cutoff
        grid_weights.append(strength * available)
        grid_radii.append(local_r)
        counts.append(raw)

    weights, radii = np.array(grid_weights), np.array(grid_radii)
    support = weights.sum(axis=0)
    observed = support > 1e-6
    weighted = (weights * radii).sum(axis=0) / np.maximum(support, 1e-12)
    domain = ndimage.binary_closing(observed, iterations=3)
    labels, _ = ndimage.label(domain)
    areas = np.bincount(labels.ravel())[1:]
    if len(areas) == 0:
        raise ValueError("No connected head chart")
    domain = labels == areas.argmax() + 1
    holes, _ = ndimage.label(ndimage.binary_fill_holes(domain) & ~domain)
    sizes = np.bincount(holes.ravel())
    domain |= (holes > 0) & (sizes[holes] < .005 * width * height)
    crown_fill = np.zeros_like(domain)
    if clean_boundary:
        beta = np.linspace(lower[1], upper[1], height)
        rounded = ndimage.binary_opening(domain, iterations=4)
        domain[beta > .30] = rounded[beta > .30]
        # Support a narrow cradle-shaped gap bracketed by observed hair. The
        # kernel is wider across the crown than down the forehead.
        kernel_width = 2 * round(width * .05) + 1
        crown_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_width, 15))
        closed = cv2.morphologyEx(domain.astype(np.uint8), cv2.MORPH_CLOSE, crown_kernel) > 0
        near = ndimage.distance_transform_edt(~domain) <= 14
        crown_fill = closed & ~domain & near & (beta[:, None] < -.68)
        domain |= crown_fill

    smoothed_edge = crown_edge_gaps(domain, lower, upper) if refine_crown_edge else np.zeros_like(domain)
    domain |= smoothed_edge

    # Use a smooth low-frequency value where adjoining observations leave a
    # small unsupported chart fragment. Keep the mapped support elsewhere.
    indices = ndimage.distance_transform_edt(~observed, return_distances=False, return_indices=True)
    filled = weighted[tuple(indices)]
    density = ndimage.gaussian_filter(domain.astype(np.float64), 2.25)
    filtered = ndimage.gaussian_filter(filled * domain, 2.25) / np.maximum(density, 1e-9)
    final = np.where(observed, .24 * weighted + .76 * filtered, filtered)
    if np.any(crown_fill):
        smooth = ndimage.gaussian_filter(weighted * observed, 7.0)
        smooth /= np.maximum(ndimage.gaussian_filter(observed.astype(np.float64), 7.0), 1e-9)
        # Weight the interpolating field most at the center of the gap.
        feather = smoothstep(ndimage.distance_transform_edt(~observed) / 6.0)
        join = ndimage.gaussian_filter(crown_fill.astype(np.float64), 2.5)
        amount = np.minimum(1, join * 3) * feather
        final = final * (1 - amount) + smooth * amount
    return final, domain, {
        "interpolated_head_chart_cells": int(np.count_nonzero(domain & ~observed)),
        "cradle_gap_crown_cells": int(np.count_nonzero(crown_fill)),
        "smoothed_crown_edge_cells": int(np.count_nonzero(smoothed_edge)),
        "chart_cells_observed_by_each_view": {
            view: int(np.count_nonzero((count > 0) & domain)) for view, count in zip(VIEWS, counts)
        },
    }, observed


def fitted_crown(radii, valid, horizontal, depthward):
    # Fit a low-curvature radius field to reliable upper-head samples in
    # direction coordinates. A quadratic also stays finite at the upper pole.
    design = np.stack((np.ones_like(horizontal), horizontal, depthward, horizontal ** 2,
                       horizontal * depthward, depthward ** 2), axis=-1)
    samples, reference = design[valid], radii[valid]
    if len(reference) < 50:
        return radii
    weights = np.ones(len(reference))
    for _ in range(3):
        coefficients = np.linalg.lstsq(samples * weights[:, None], reference * weights, rcond=None)[0]
        error = (samples @ coefficients - reference) / (.025 * np.median(reference))
        weights = (1 + error ** 2) ** -.5
    minimum, maximum = np.quantile(reference, [.02, .98])
    return np.clip(design @ coefficients, minimum, maximum)


def complete_surface(values, domain, observed, lower, upper, pivot, camera, landmarks):
    """Fair the sampled radial surface and continue the upper rim into a smooth crown."""
    height, width = values.shape
    yaw, pitch = np.meshgrid(np.linspace(lower[0], upper[0], width),
                             np.linspace(lower[1], upper[1], height))
    scale = height / 340
    first = np.min(np.where(domain, pitch, np.inf), axis=0)
    central = first[(np.abs(yaw[0]) < .55) & np.isfinite(first)]
    if not len(central):
        raise ValueError("No measured crown in the main head chart")
    top = max(np.deg2rad(-86.5), np.quantile(central, .24) - .26)
    rear_limit = np.deg2rad(130) - np.deg2rad(42) * smoothstep((-pitch - .35) / .60)
    # Taper the frontal crown extension toward the upper side rims. The
    # height reference comes from this subject, including the recorded hair.
    upper_rim = top + .16 * (yaw / 1.65) ** 2
    additions = ((pitch >= upper_rim) & (pitch < first) & np.isfinite(first)
                 & (np.abs(yaw) < 1.76) & (first - pitch < .49) & (first < -.48))
    clipped = (domain | additions) & (np.abs(yaw) < rear_limit)
    signed = ndimage.distance_transform_edt(clipped) - ndimage.distance_transform_edt(~clipped)
    crown_rim = smoothstep((-pitch - .48) / .32)
    smooth_rim = ndimage.gaussian_filter(signed, 2.5 * scale)
    clipped = (smooth_rim + crown_rim * (ndimage.gaussian_filter(signed, 7 * scale) - smooth_rim)) > 0
    labels, _ = ndimage.label(clipped)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        raise ValueError("Empty head after crown regularization")
    finished = ndimage.binary_fill_holes(labels == sizes.argmax())

    # Pull the unmeasured cap radius from the observed crown. Fair it more
    # strongly than the visible face, where the eyelids, nose and lips keep detail.
    nearest = tuple(ndimage.distance_transform_edt(~domain, return_distances=False, return_indices=True))
    radii = np.where(domain, values, values[nearest])
    def smooth(sigma):
        weight = ndimage.gaussian_filter(finished.astype(float), sigma * scale)
        return ndimage.gaussian_filter(radii * finished, sigma * scale) / np.maximum(weight, 1e-8)

    direction = np.stack((np.cos(pitch) * np.sin(yaw), np.sin(pitch),
                          -np.cos(pitch) * np.cos(yaw)), axis=-1)
    local = pivot + direction * radii[..., None]
    projected = local @ np.asarray(camera["intrinsics"]).T
    xy = projected[..., :2] / np.maximum(projected[..., 2:], 1e-6)
    frame = np.asarray(camera["frame_from_native"])
    points = landmarks @ frame[:2, :2].T + frame[:2, 2]
    eye = np.mean(np.linalg.norm(points[[36, 42]] - points[[39, 45]], axis=1))
    distance = np.full(radii.shape, np.inf)
    for pl, pr in ((36, 42), (42, 48), (27, 36), (48, 60)):
        band = points[pl:pr]
        extent = np.maximum(np.ptp(band, axis=0) * .62, .25 * eye)
        scaled = (xy - band.mean(0)) / extent
        distance = np.minimum(distance, np.linalg.norm(scaled, axis=-1))
    feature = (1 - smoothstep((distance - .72) / 1.25)) * (1 - smoothstep((np.abs(yaw) - .68) / .52))
    crown = smoothstep((-pitch - .47) / .38)
    regular = smooth(2.8)
    filtered = regular + .82 * feature * (smooth(.85) - regular)
    fit_domain = observed & domain & (pitch < -.52) & (np.abs(yaw) < 1.72)
    fit_domain &= ndimage.distance_transform_edt(domain) > 5 * scale
    dome = fitted_crown(regular, fit_domain, direction[..., 0], direction[..., 2])
    filtered += crown * (dome - filtered)
    return filtered, finished, {
        "added_crown_cells": int((finished & ~domain & (pitch < -.53)).sum()),
        "removed_rim_cells": int((domain & ~finished).sum()),
        "interpolated_chart_cells": int((finished & ~observed).sum()),
        "upper_crown_angle_degrees": float(np.rad2deg(top)),
    }


def reconstruct(depth, roi, output, target, depth_offset, silhouette_margin, record_support=False, *,
                refine_crown_edge=False, front_landmarks=None, ear_masks=None):
    cv2.setNumThreads(4)
    spec = json.loads(roi.read_text(encoding="utf-8"))
    front, cameras, points, weights, recovered = head_samples(depth, spec, silhouette_margin, refine_crown_edge, ear_masks)
    pivot, observations = radial_observations(cameras, points, weights, depth_offset)
    all_angles = np.concatenate([observation[0] for observation in observations.values()])
    lower, upper = np.quantile(all_angles, [.00015, .99985], axis=0)
    lower -= .045
    upper += .045
    if front_landmarks is not None:
        lower[1] = min(lower[1], np.deg2rad(-87))
    aspect = (upper[0] - lower[0]) / (upper[1] - lower[1])
    height = int(np.sqrt(target / .62 / aspect))
    for _ in range(3):
        width = round(height * aspect)
        values, domain, metrics, observed = radius_map(observations, lower, upper, height, width, bool(silhouette_margin),
                                                       refine_crown_edge)
        if front_landmarks is not None:
            values, domain, completion = complete_surface(values, domain, observed, lower, upper, pivot,
                                                          cameras["F"], np.asarray(front_landmarks))
            metrics["continuous_surface"] = completion
        vertices, faces, uv = make_mesh(values, domain, lower, upper, pivot, front)
        if abs(len(vertices) - target) < .008 * target:
            break
        height = round(height * np.sqrt(target / len(vertices)))
    output.mkdir(parents=True, exist_ok=False)
    extra = {}
    if record_support:
        x = np.rint((uv[:, 0]-.025)*(width-1)/.95).astype(int)
        y = np.rint((.975-uv[:, 1])*(values.shape[0]-1)/.95).astype(int)
        extra["depth_supported"] = observed[y, x]
    np.savez_compressed(output / "mesh.npz", vertices=vertices, faces=faces, uv=uv, **extra)
    (output / "camera.json").write_text(json.dumps({"views": cameras}, indent=2)+"\n", encoding="utf-8")
    report = {
        "method": ("one surface fitted to three-view depth, with a fair upper dome"
                   if front_landmarks is not None else "single observed radius per angular coordinate, shared three-view depth"),
        "template_geometry": None,
        "geometry_backend": "python",
        "source_roi": roi.name,
        "source_depth": depth.name,
        "input_head_samples": {view:len(points[view]) for view in VIEWS},
        "vertex_count": len(vertices),
        "triangle_count": len(faces),
        "angular_grid_wh": [values.shape[1], values.shape[0]],
        "angular_limits_degrees": np.rad2deg([lower, upper]).tolist(),
        "pivot_in_front_camera": pivot.tolist(),
        "pivot_back_offset_in_front_half_head_widths": depth_offset,
        "cross_view_silhouette_margin_px": silhouette_margin,
        **metrics,
    }
    if refine_crown_edge:
        report["recovered_crown_depth_pixels"] = recovered
        if "depth_polygons" in spec:
            report["depth_outline"] = "upper_convex_envelope"
    (output / "geometry_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vertices", type=int, default=150000)
    parser.add_argument("--pivot-depth", type=float, default=.73)
    parser.add_argument("--silhouette-margin", type=float, default=10)
    args = parser.parse_args()
    reconstruct(args.depth, args.roi, args.output, args.vertices, args.pivot_depth, args.silhouette_margin)
