"""Validate geometric changes to an open face mesh with unchanged topology."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


MAX_VERTEX_STEP = 0.04
AREA_RATIO_LIMITS = (0.2, 3.0)
EDGE_RATIO_LIMITS = (0.4, 2.5)
MIN_NORMAL_COSINE = 0.1


def _triangle_overlap(a, b, tolerance):
    """Test paired triangles using face, edge-cross and coplanar axes."""
    # A common local origin keeps projection tolerances in mesh-length units.
    origin = a[:, :1]
    a = a - origin
    b = b - origin
    edge_a = np.roll(a, -1, axis=1) - a
    edge_b = np.roll(b, -1, axis=1) - b
    normal_a = np.cross(edge_a[:, 0], edge_a[:, 1])[:, None, :]
    normal_b = np.cross(edge_b[:, 0], edge_b[:, 1])[:, None, :]
    edge_cross = np.cross(edge_a[:, :, None, :], edge_b[:, None, :, :])
    axes = np.concatenate((
        normal_a, normal_b, edge_cross.reshape(-1, 9, 3),
        np.cross(normal_a, edge_a), np.cross(normal_b, edge_b),
    ), axis=1)
    margin = tolerance * np.linalg.norm(axes, axis=-1)
    a_projection = np.einsum("pvi,pai->pav", a, axes)
    b_projection = np.einsum("pvi,pai->pav", b, axes)
    separation = (
        (a_projection.max(axis=-1) + margin < b_projection.min(axis=-1))
        | (b_projection.max(axis=-1) + margin < a_projection.min(axis=-1))
    )
    return ~np.any(separation, axis=1)


def _intersections(vertices, faces, changed, tolerance):
    """Return overlapping disjoint-index pairs incident to changed faces."""
    corners = vertices[faces]
    lower, upper = corners.min(axis=1), corners.max(axis=1)
    center = (lower + upper) / 2
    radius = (upper - center).max(axis=1)
    index = cKDTree(center)
    changed_indices = np.flatnonzero(changed)
    biggest_radius = radius.max()
    pair_keys = []
    exact_test_count = 0
    for start in range(0, len(changed_indices), 512):
        group = changed_indices[start:start + 512]
        nearby = index.query_ball_point(
            center[group], radius[group] + biggest_radius + tolerance, p=np.inf,
        )
        first = np.repeat(group, [len(neighbors) for neighbors in nearby])
        second = np.concatenate(nearby).astype(np.int64)
        candidate = (~changed[second] | (first < second)) & np.all(
            (lower[first] <= upper[second] + tolerance)
            & (lower[second] <= upper[first] + tolerance), axis=1,
        )
        first, second = first[candidate], second[candidate]
        disjoint = ~np.any(faces[first, :, None] == faces[second, None, :], axis=(1, 2))
        first, second = first[disjoint], second[disjoint]
        exact_test_count += len(first)
        overlap = _triangle_overlap(corners[first], corners[second], tolerance)
        first, second = first[overlap], second[overlap]
        pair_keys.append(np.minimum(first, second) * len(faces) + np.maximum(first, second))
    keys = np.concatenate(pair_keys) if pair_keys else np.empty(0, dtype=np.int64)
    return keys, exact_test_count


def _metrics(values):
    if len(values) == 0:
        return None
    return {"min": float(values.min()), "max": float(values.max())}


def validate_local_geometry(vertices, refined, triangles, protected, edges=None) -> dict:
    """Check fixed topology, bounded deformation, and new local overlaps.

    Intersections are checked between disjoint-index triangle pairs, with at
    least one changed triangle. Incident triangles and unchanged areas are
    outside the overlap check. Existing overlap pairs are reported separately.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    refined = np.asarray(refined, dtype=np.float64)
    faces = np.asarray(triangles)
    protected = np.asarray(protected)
    if (
        vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
        or vertices.shape != refined.shape or not np.isfinite(vertices).all()
        or not np.isfinite(refined).all() or protected.shape != (len(vertices),)
        or protected.dtype != bool or faces.ndim != 2 or faces.shape[1] != 3
        or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
        or np.any(faces < 0) or np.any(faces >= len(vertices))
    ):
        raise ValueError("Invalid face mesh, protected vertex mask or refined coordinates")

    face_edges = np.sort(faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
    unique_edges, incidence = np.unique(face_edges, axis=0, return_counts=True)
    if edges is not None:
        if not np.array_equal(np.unique(np.sort(edges, axis=1), axis=0), unique_edges):
            raise ValueError("Edges differ from the triangle topology")
    length_scale = max(float(np.ptp(vertices, axis=0).max()), 1e-12)
    tolerance = length_scale * 1e-9
    displacement_epsilon = length_scale * np.finfo(np.float32).eps
    displacement = np.linalg.norm(refined - vertices, axis=1)
    moved = displacement > 0
    changed = np.any(moved[faces], axis=1)
    changed_edges = unique_edges[np.any(moved[unique_edges], axis=1)]
    regions = faces[changed]

    old_corners = vertices[regions]
    new_corners = refined[regions]
    old_cross = np.cross(old_corners[:, 1] - old_corners[:, 0], old_corners[:, 2] - old_corners[:, 0])
    new_cross = np.cross(new_corners[:, 1] - new_corners[:, 0], new_corners[:, 2] - new_corners[:, 0])
    old_area = np.linalg.norm(old_cross, axis=1)
    new_area = np.linalg.norm(new_cross, axis=1)
    old_edge_length = np.linalg.norm(vertices[changed_edges[:, 1]] - vertices[changed_edges[:, 0]], axis=1)
    new_edge_length = np.linalg.norm(refined[changed_edges[:, 1]] - refined[changed_edges[:, 0]], axis=1)
    if np.any(old_area <= tolerance**2) or np.any(old_edge_length <= tolerance):
        raise ValueError("Baseline mesh has a degenerate face or edge in the proposed region")
    area_ratio = new_area / old_area
    edge_ratio = new_edge_length / old_edge_length
    cosine = np.einsum("ij,ij->i", old_cross, new_cross) / np.maximum(old_area * new_area, tolerance**4)
    rim = np.unique(unique_edges[incidence == 1])
    unprotected_rim = rim[~protected[rim]]
    rim_faces = np.any(np.isin(faces, unprotected_rim), axis=1)

    old_pairs, old_test_count = _intersections(vertices, faces, changed, tolerance)
    new_pairs, new_test_count = _intersections(refined, faces, changed, tolerance)
    introduced = np.setdiff1d(new_pairs, old_pairs, assume_unique=True)

    def rim_pair_count(pairs):
        return int(np.count_nonzero(rim_faces[pairs // len(faces)] | rim_faces[pairs % len(faces)]))

    checks = {
        "protected_vertices_fixed": not bool(np.any(moved[protected])),
        "displacement_bounded": bool(displacement.max() <= MAX_VERTEX_STEP + displacement_epsilon),
        "changed_face_area_in_range": bool(np.all((AREA_RATIO_LIMITS[0] <= area_ratio) & (area_ratio <= AREA_RATIO_LIMITS[1]))),
        "changed_face_orientation_preserved": bool(np.all(cosine >= MIN_NORMAL_COSINE)),
        "changed_edge_length_in_range": bool(np.all((EDGE_RATIO_LIMITS[0] <= edge_ratio) & (edge_ratio <= EDGE_RATIO_LIMITS[1]))),
        "no_new_disjoint_face_intersections": len(introduced) == 0,
    }
    return {
        "accepted": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "maximum_displacement_model_units": MAX_VERTEX_STEP,
            "changed_face_area_ratio": list(AREA_RATIO_LIMITS),
            "changed_edge_length_ratio": list(EDGE_RATIO_LIMITS),
            "changed_face_min_normal_cosine": MIN_NORMAL_COSINE,
        },
        "counts": {
            "moved_vertices": int(moved.sum()),
            "affected_triangles": int(changed.sum()),
            "protected_vertices": int(protected.sum()),
            "moved_unprotected_boundary_vertices": int(moved[unprotected_rim].sum()),
        },
        "maximum_displacement_model_units": float(displacement.max()),
        "changed_face_area_ratio": _metrics(area_ratio),
        "changed_edge_length_ratio": _metrics(edge_ratio),
        "changed_face_normal_cosine": _metrics(cosine),
        "intersections": {
            "scope": "disjoint-index triangle pairs incident to changed faces, including an unprotected open rim",
            "touch_tolerance_model_units": tolerance,
            "disjoint_candidates_tested_baseline": old_test_count,
            "disjoint_candidates_tested_refined": new_test_count,
            "baseline_pairs": len(old_pairs),
            "refined_pairs": len(new_pairs),
            "inherited_pairs": int(np.intersect1d(old_pairs, new_pairs, assume_unique=True).size),
            "introduced_pairs": len(introduced),
            "baseline_pairs_touching_unprotected_rim": rim_pair_count(old_pairs),
            "refined_pairs_touching_unprotected_rim": rim_pair_count(new_pairs),
            "introduced_pairs_touching_unprotected_rim": rim_pair_count(introduced),
            "introduced_pair_examples": [list(divmod(int(key), len(faces))) for key in introduced[:12]],
        },
    }


def verify_local_geometry(vertices, refined, faces, protected):
    # Faces outside the swept bounding box cannot intersect a changed face
    # either before or after the correction.
    a, b = vertices[faces], refined[faces]
    lower = np.minimum(a.min(axis=1), b.min(axis=1))
    upper = np.maximum(a.max(axis=1), b.max(axis=1))
    changed = np.any((~protected)[faces], axis=1)
    if not changed.any():
        raise ValueError("No visible nose vertices in the source frontal camera")
    margin = np.ptp(vertices, axis=0).max()*1e-8
    eligible = np.all((lower <= upper[changed].max(axis=0)+margin)
                      & (upper >= lower[changed].min(axis=0)-margin), axis=1)
    checks = validate_local_geometry(vertices, refined, faces[eligible], protected)
    checks["swept_bounding_box_candidates"] = int(eligible.sum())
    return checks
