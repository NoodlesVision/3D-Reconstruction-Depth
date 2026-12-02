"""Size a native head UV chart from the three source-photo projection Jacobians."""

import numpy as np


def _weighted_quantile(values, weights, quantiles):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    indices = np.searchsorted(cumulative, np.asarray(quantiles) * cumulative[-1], side="left")
    return values[order[np.minimum(indices, len(order) - 1)]]


def _projected_differential(camera, centers, normals, surface_uv, is_front):
    intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
    transform = np.asarray(camera["world_to_camera"], dtype=np.float64)
    frame_from_native = np.asarray(camera["native_to_frame"], dtype=np.float64)
    native_width, native_height = map(int, camera["native_wh"])
    if (
        intrinsics.shape != (3, 3) or transform.shape != (4, 4) or frame_from_native.shape != (3, 3)
        or min(native_width, native_height) < 2
        or not all(np.isfinite(m).all() for m in (intrinsics, transform, frame_from_native))
        or not np.allclose(intrinsics[2], (0, 0, 1))
        or not np.allclose(frame_from_native[2], (0, 0, 1))
        or not np.allclose(transform[3], (0, 0, 0, 1))
        or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0
        or not np.allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-3)
        or np.linalg.det(transform[:3, :3]) <= 0
    ):
        raise ValueError("Invalid camera projection or full-resolution source dimensions")

    rotation, translation = transform[:3, :3], transform[:3, 3]
    origin = -translation @ rotation
    direction = origin - centers
    cosine = (direction * normals).sum(axis=1) / np.maximum(np.linalg.norm(direction, axis=1), 1e-12)
    camera_centers = centers @ rotation.T + translation
    z = camera_centers[:, 2]
    positive_z = np.maximum(z, 1e-6)
    frame = (camera_centers @ intrinsics[:2].T) / positive_z[:, None]
    native_from_frame = np.linalg.inv(frame_from_native)
    native = frame @ native_from_frame[:2, :2].T + native_from_frame[:2, 2]
    in_source = (
        (native[:, 0] >= -.5) & (native[:, 0] < native_width - .5)
        & (native[:, 1] >= -.5) & (native[:, 1] < native_height - .5)
    )
    visible = (z > 1e-6) & (cosine > .035) & in_source
    confidence = np.ones_like(z)
    residual = np.zeros_like(z)
    frame_fields = {
        key: np.asarray(camera[key]) for key in ("depth", "valid", "head_mask", "mesh_depth", "confidence")
        if camera.get(key) is not None
    }
    if frame_fields:
        shape = next(iter(frame_fields.values())).shape
        if len(shape) != 2 or min(shape) < 2 or any(value.shape != shape for value in frame_fields.values()):
            raise ValueError("Optional camera evidence arrays must share one two-dimensional inference frame")
        height, width = shape
        x, y = frame.T
        visible &= (x >= -.5) & (x < width - .5) & (y >= -.5) & (y < height - .5)
        xy = np.rint(np.clip(frame, (0, 0), (width - 1, height - 1))).astype(np.int64)
        rows, cols = xy[:, 1], xy[:, 0]
        if "depth" in frame_fields:
            observed = frame_fields["depth"][rows, cols]
            valid = np.isfinite(observed) & (observed > 0)
            residual = np.where(valid, np.abs(z - observed) / np.maximum(observed, 1e-6), np.inf)
            visible &= valid & (z <= 1.04 * observed)
        if "mesh_depth" in frame_fields:
            near = frame_fields["mesh_depth"][rows, cols]
            visible &= z <= near + np.maximum(z * .008, .001)
        for key in ("valid", "head_mask"):
            if key in frame_fields:
                visible &= frame_fields[key][rows, cols] > 0
        if "confidence" in frame_fields:
            # The baker already supplies a normalized [0, 1] confidence map.
            confidence = np.clip(frame_fields["confidence"][rows, cols], 0, 1)
    score = np.maximum(cosine, 0) ** 1.8 * (.45 + .55 * confidence) * np.exp(-residual / .04)
    if is_front:
        angle = np.clip((cosine - .28) / (.65 - .28), 0, 1)
        depth_match = np.clip((.028 - residual) / (.028 - .007), 0, 1)
        score *= 1 + 3 * (angle ** 2 * (3 - 2 * angle)) * (depth_match ** 2 * (3 - 2 * depth_match))
    strict = np.where(visible & np.isfinite(score) & (residual <= .04), score, 0)
    relaxed = np.where(visible & np.isfinite(score) & (residual <= .105), score, 0)

    # Chain the surface's local 3D-UV inverse, analytic perspective derivative,
    # and the affine conversion from the inference frame to original pixels.
    camera_uv = rotation @ surface_uv
    frame_uv = (
        intrinsics[:2] @ camera_uv - frame[:, :, None] * camera_uv[:, 2:3, :]
    ) / positive_z[:, None, None]
    native_uv = native_from_frame[:2, :2] @ frame_uv
    return native_uv, strict, relaxed, (native_width, native_height)


def _pixel_steps(jacobian, interior_width_height):
    samples = jacobian / np.asarray(interior_width_height)[None, None, :]
    u, v = samples[:, :, 0], samples[:, :, 1]
    uu, vv, uv = (u * u).sum(axis=1), (v * v).sum(axis=1), (u * v).sum(axis=1)
    farthest = np.sqrt(.5 * (uu + vv + np.hypot(uu - vv, 2 * uv)))
    return np.column_stack((np.sqrt(uu), np.sqrt(vv), farthest))


def _dimensions(native_size, gutter, alignment, max_side, max_texels):
    def aligned_size(scale):
        return tuple((np.ceil((native_size * scale + 2 * gutter) / alignment) * alignment).astype(int))

    def fits(size):
        return (max_side is None or max(size) <= max_side) and (max_texels is None or np.prod(size) <= max_texels)

    native = aligned_size(1)
    if fits(native):
        return native, native, 1.0
    if not fits(aligned_size(.001)):
        raise ValueError("The explicit atlas budget cannot accommodate the gutter and alignment")
    # When an explicit delivery budget applies, retain one scale for both UV
    # axes and account for the final integer alignment inside the limit.
    lo, hi = .001, 1.
    for _ in range(45):
        middle = (lo + hi) * .5
        if fits(aligned_size(middle)):
            lo = middle
        else:
            hi = middle
    return aligned_size(lo), native, lo


def estimate_head_atlas_layout(
    vertices, faces, uv, uv_faces, cameras, *,
    gutter=14, density_quantile=.95, align=16, max_side=None, max_texels=None,
):
    """Return `((width, height), report)` for a native (non-overlapping) UV chart.

    Each camera mapping needs `intrinsics`, `world_to_camera`, `native_to_frame`,
    and `native_wh`. The optional inference-frame arrays are `depth`, `valid`,
    `head_mask`, `mesh_depth`, and normalized `confidence`. Camera key F is
    the preferred front source. Geometry uses consistently outward winding.

    The chart retains one texture scale after allowance for diagonal
    stretching. Only an explicitly supplied pixel budget can reduce that
    scale. Every report distinguishes the proposed density from the achieved
    density and can be JSON serialized.
    """
    if not 0 < density_quantile < 1 or gutter < 0 or align < 1 or not cameras:
        raise ValueError("Expected at least one camera and a positive, bounded sampling policy")
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    uv = np.asarray(uv, dtype=np.float64)
    uv_faces = faces if uv_faces is None else np.asarray(uv_faces)
    if (
        vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
        or uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all()
        or np.any((uv < -1e-6) | (uv > 1 + 1e-6))
        or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or uv_faces.shape != faces.shape
        or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)
        or uv_faces.dtype.kind not in "iu" or uv_faces.min() < 0 or uv_faces.max() >= len(uv)
    ):
        raise ValueError("Expected matching 3D and UV triangles in the native chart")
    xyz, st = vertices[faces], uv[uv_faces]
    edge_3d = (xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1)
    edge_uv = (st[:, 1:] - st[:, :1]).transpose(0, 2, 1)
    determinant = edge_uv[:, 0, 0] * edge_uv[:, 1, 1] - edge_uv[:, 0, 1] * edge_uv[:, 1, 0]
    normal = np.cross(edge_3d[:, :, 0], edge_3d[:, :, 1])
    normal_length = np.linalg.norm(normal, axis=1)
    usable = (np.abs(determinant) > 1e-13) & (normal_length > 1e-12)
    if not usable.any():
        raise ValueError("No usable 3D and UV triangles for density estimation")
    centers = xyz[usable].mean(axis=1)
    normal = normal[usable] / normal_length[usable, None]
    uv_area = np.abs(determinant[usable]) * .5
    surface_uv = edge_3d[usable] @ np.linalg.inv(edge_uv[usable])

    projections = [
        _projected_differential(camera, centers, normal, surface_uv, label == "F")
        for label, camera in cameras.items()
    ]
    strict = np.column_stack([result[1] for result in projections])
    relaxed = np.column_stack([result[2] for result in projections])
    scores = np.where((strict > 0).any(axis=1, keepdims=True), strict, relaxed)
    supported = scores.max(axis=1) > 0
    if not supported.any():
        raise ValueError("No visible source-photo projections for sizing the head atlas")
    owners = scores.argmax(axis=1)
    owner_jacobian = np.empty((len(centers), 2, 2), dtype=np.float64)
    for index, result in enumerate(projections):
        owned = owners == index
        owner_jacobian[owned] = result[0][owned]
    jacobian = owner_jacobian[supported]
    weights = uv_area[supported]
    axes = np.linalg.norm(jacobian, axis=1)
    native_axis_size = np.array([
        _weighted_quantile(axes[:, axis], weights, density_quantile) for axis in range(2)
    ])
    if not np.isfinite(native_axis_size).all() or native_axis_size.min() < 1:
        raise ValueError("Degenerate source-pixel density for the native chart")
    antialias_scale = max(1., float(_weighted_quantile(
        _pixel_steps(jacobian, native_axis_size)[:, 2], weights, density_quantile
    )))
    interior = native_axis_size * antialias_scale
    size, native_size, budget_scale = _dimensions(interior, gutter, align, max_side, max_texels)
    steps = _pixel_steps(jacobian, np.asarray(size) - 2 * gutter)
    percentiles = (0.10, 0.50, 0.90, 0.95, 0.99)
    camera_details = {}
    for index, label in enumerate(cameras):
        owned = supported & (owners == index)
        owned_steps = steps[owners[supported] == index, 2]
        camera_details[str(label)] = {
            "original_size_wh": list(projections[index][3]),
            "sizing_triangles": int(owned.sum()),
            "sizing_uv_area_fraction": float(uv_area[owned].sum() / weights.sum()),
            "max_direction_source_pixels_per_texel_p50_p95": (
                _weighted_quantile(owned_steps, uv_area[owned], (.5, .95)).tolist()
                if len(owned_steps) else None
            ),
        }
    report = {
        "method": "UV-area weighted native-photo projection Jacobians on visible triangle centers",
        "selected_wh": [int(dimension) for dimension in size],
        "selected_inner_wh": [int(dimension - 2 * gutter) for dimension in size],
        "uncapped_wh": [int(dimension) for dimension in native_size],
        "gutter_px": gutter,
        "alignment_px": align,
        "density_quantile": density_quantile,
        "native_axis_size_before_diagonal_allowance": native_axis_size.tolist(),
        "diagonal_allowance_scale": antialias_scale,
        "uniform_budget_scale": budget_scale,
        "triangles_with_photo_evidence": int(supported.sum()),
        "uv_area_with_photo_evidence_fraction": float(weights.sum() / uv_area.sum()),
        "source_pixels_per_texel": {
            label: dict(zip(("p10", "p50", "p90", "p95", "p99"), _weighted_quantile(steps[:, index], weights, percentiles).tolist()))
            for index, label in enumerate(("u_step", "v_step", "max_direction_step"))
        },
        "eligible_uv_area_with_at_most_one_source_pixel_per_texel_step": float(weights[steps[:, 2] <= 1].sum() / weights.sum()),
        "cameras": camera_details,
    }
    return tuple(map(int, size)), report
