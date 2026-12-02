"""Build a single observed head surface from case 9 full-frame depth estimates."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


VIEWS = ("F", "L", "R")


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def head_samples(depth_dir, outlines, silhouette_margin):
    cameras, positions, reliability = {}, {}, {}
    silhouette = {}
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
        outline = (np.asarray(outlines["polygons"][view]) + .5) * source_size / reference_size - .5
        outline = outline @ frame[:2, :2].T + frame[:2, 2]
        mask = np.zeros(depth.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(outline).astype(np.int32)], 1)
        valid &= mask > 0
        if not valid.any():
            raise ValueError(f"No depth samples inside the head outline for {view}")
        edge_distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        silhouette[view] = mask.copy()
        # A camera-side cradle occludes a narrow section of the crown. Only
        # for cross-view outline testing, bridge that top contour indentation.
        top = int(.265 * h)
        top_contour = np.rint(outline[outline[:, 1] < top + .035 * h]).astype(np.int32)
        if len(top_contour) >= 3:
            hull = np.zeros_like(mask)
            cv2.fillConvexPoly(hull, cv2.convexHull(top_contour), 1)
            silhouette[view][:top] |= hull[:top]
        # Lightly filter sensor-grid variation, avoiding blur between depths
        # across the annotated silhouette.
        support = ndimage.gaussian_filter(valid.astype(np.float32), .82)
        numerator = ndimage.gaussian_filter(np.where(valid, depth, 0), .82)
        depth = numerator / np.maximum(support, 1e-6)
        y, x = np.indices(depth.shape, dtype=np.float32)
        xy = np.stack((x, y, np.ones_like(x)), axis=-1)
        local = (xy @ np.linalg.inv(intrinsics).T) * depth[..., None]
        normals = np.cross(np.gradient(local, axis=1), np.gradient(local, axis=0))
        cosine = np.abs(np.einsum("ijk,ijk->ij", normals, local)) / np.maximum(
            np.linalg.norm(normals, axis=-1) * np.linalg.norm(local, axis=-1), 1e-8,
        )
        confidence = np.clip(conf[valid] / np.median(conf[valid]), .18, 2)
        boundary = .12 + .88 * smoothstep((edge_distance[valid] - 1) / 5)
        reliability[view] = confidence * boundary * np.clip(cosine[valid], .14, 1)**1.35
        world = (local[valid] - world_to_camera[:3, 3]) @ world_to_camera[:3, :3]
        positions[view] = world @ front[:3, :3].T + front[:3, 3]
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
    if silhouette_margin:
        positions, reliability = constrain_samples(front, cameras, silhouette, positions, reliability, silhouette_margin)
    return front, cameras, positions, reliability


def constrain_samples(front, cameras, masks, positions, reliability, margin):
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
        rel = points[view] - pivot
        radius = np.linalg.norm(rel, axis=1)
        theta = np.arctan2(rel[:, 0], -rel[:, 2])
        beta = np.arcsin(rel[:, 1] / radius)
        camera_direction = np.asarray(cameras[view]["center_in_front"]) - pivot
        yaw = np.arctan2(camera_direction[0], -camera_direction[2])
        # The chart ends behind the ears and stays clear of the back-side seam.
        use = (np.abs(theta) < np.deg2rad(135)) & (np.abs(beta) < np.deg2rad(87))
        use &= (radius > .20 * half_width) & (radius < 2.8 * half_width)
        quality = weights[view] * np.exp(-.5 * ((theta - yaw) / .85)**2)
        if view == "F":
            quality *= 1 + 3.5 * np.exp(-(theta / .72)**4)
        observations[view] = (np.column_stack((theta[use], beta[use])), radius[use], quality[use])
    return pivot, observations


def radius_map(observations, lower, upper, height, width, clean_boundary):
    cutoff = max(2.2, width / 240)
    shape = height, width
    grid_weights, grid_radii, counts = [], [], []
    for view in VIEWS:
        angles, radii, quality = observations[view]
        pixel = (angles - lower) / (upper - lower) * [width - 1, height - 1]
        x, y = np.rint(pixel).astype(np.int32).T
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        index = y[valid] * width + x[valid]
        raw = np.bincount(index, minlength=width * height).reshape(shape)
        distance = ndimage.distance_transform_edt(raw == 0)
        w = np.bincount(index, weights=quality[valid], minlength=width * height).reshape(shape)
        r = np.bincount(index, weights=quality[valid] * radii[valid], minlength=width * height).reshape(shape)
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
        "chart_cells_observed_by_each_view": {
            view: int(np.count_nonzero((count > 0) & domain)) for view, count in zip(VIEWS, counts)
        },
    }, observed


def make_mesh(radial, domain, lower, upper, pivot, front):
    height, width = radial.shape
    theta, beta = np.meshgrid(np.linspace(lower[0], upper[0], width), np.linspace(lower[1], upper[1], height))
    directions = np.stack((np.cos(beta) * np.sin(theta), np.sin(beta), -np.cos(beta) * np.cos(theta)), axis=-1)
    local = pivot + directions * radial[..., None]
    world = (local - front[:3, 3]) @ front[:3, :3]
    xx, yy = np.meshgrid(np.linspace(.025, .975, width), np.linspace(.975, .025, height))
    uv = np.column_stack((xx.ravel(), yy.ravel()))
    index = np.arange(width * height, dtype=np.int32).reshape(height, width)
    top_left, top_right, bottom_left, bottom_right = (
        index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:],
    )
    faces = np.concatenate((
        np.stack((top_left, bottom_left, top_right), axis=-1).reshape(-1, 3),
        np.stack((top_right, bottom_left, bottom_right), axis=-1).reshape(-1, 3),
    ))
    faces = faces[domain.ravel()[faces].all(axis=1)]
    used, index = np.unique(faces, return_inverse=True)
    return world.reshape(-1, 3)[used], index.reshape(faces.shape).astype(np.int32), uv[used]


def reconstruct(depth, roi, output, target, depth_offset, silhouette_margin, record_support=False):
    cv2.setNumThreads(4)
    spec = json.loads(roi.read_text(encoding="utf-8"))
    front, cameras, points, weights = head_samples(depth, spec, silhouette_margin)
    pivot, observations = radial_observations(cameras, points, weights, depth_offset)
    all_angles = np.concatenate([observation[0] for observation in observations.values()])
    lower, upper = np.quantile(all_angles, [.00015, .99985], axis=0)
    lower -= .045
    upper += .045
    aspect = (upper[0] - lower[0]) / (upper[1] - lower[1])
    height = int(np.sqrt(target / .62 / aspect))
    for _ in range(3):
        width = round(height * aspect)
        values, domain, metrics, observed = radius_map(observations, lower, upper, height, width, bool(silhouette_margin))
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
        "method": "single observed radius per angular coordinate, shared three-view depth",
        "template_geometry": None,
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
