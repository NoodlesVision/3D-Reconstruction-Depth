"""Photo-source selection and seam-local display leveling for the head atlas."""

from inspect import signature

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg


CONTROL_MAX_SIDE = 784
MAX_RGB_OFFSET = 18
MIN_SOURCE_SCORE_RATIO = .65
NEIGHBORS = (
    (np.s_[:, :-1], np.s_[:, 1:]),
    (np.s_[:-1, :], np.s_[1:, :]),
)


def control_size(width, height):
    scale = min(1., CONTROL_MAX_SIDE / max(width, height))
    return round(width * scale), round(height * scale)


def eligible_sources(scores):
    return (scores > 0) & (scores >= MIN_SOURCE_SCORE_RATIO * scores.max(axis=-1, keepdims=True))


def select_overlap_sources(observations, scores):
    """Choose coherent seams on the control atlas without enlarging photo support."""
    eligible = eligible_sources(scores)
    baseline = scores.argmax(axis=-1).astype(np.int8)
    active = np.flatnonzero(eligible.any(axis=(0, 1)))
    planned = np.full(baseline.shape, -1, dtype=np.int8)
    if len(active) < 2 or not (eligible.sum(axis=-1) > 1).any():
        return planned, {"applied": False, "reason": "No eligible photo overlap"}

    photos = [cv2.UMat(observations[index]) for index in active]
    masks = [cv2.UMat(eligible[..., index].astype(np.uint8) * 255) for index in active]
    cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD").find(photos, [(0, 0)] * len(active), masks)
    remaining = np.zeros_like(eligible)
    for index, mask in zip(active, masks):
        remaining[..., index] = eligible[..., index] & (mask.get() != 0)
    supported = remaining.any(axis=-1)
    owner = np.where(remaining, scores, 0).argmax(axis=-1)
    changed = supported & (owner != baseline)
    planned[changed] = owner[changed]
    return planned, {
        "method": "GraphCut color and gradient seam selection",
        "applied": bool(changed.any()),
        "eligible_score_ratio": MIN_SOURCE_SCORE_RATIO,
        "control_pixels_reassigned": int(changed.sum()),
        "control_pixels_kept_without_cut_label": int((eligible.any(axis=-1) & ~supported).sum()),
    }


def select_texel_sources(scores, planned):
    """Revalidate a control-grid source at native resolution before sampling."""
    source = scores.argmax(axis=1).astype(np.int8)
    source[scores.max(axis=1) <= 0] = -1
    reassigned = 0
    if planned is not None:
        chosen = np.maximum(planned, 0)
        allowed = (planned >= 0) & eligible_sources(scores)[np.arange(len(scores)), chosen]
        reassigned = int(np.count_nonzero(allowed & (source != planned)))
        source[allowed] = planned[allowed]
    return source, reassigned


def lowpass(colors, valid, sigma=2.0):
    weight = valid.astype(np.float32)
    numerator = cv2.GaussianBlur(colors.astype(np.float32) * weight[..., None], (0, 0), sigma)
    amount = cv2.GaussianBlur(weight, (0, 0), sigma)
    return numerator / np.maximum(amount[..., None], 1e-6)


def native_source_jumps(rgb, owners, width, height):
    """Gather signed RGB steps on native edges before reducing the grid."""
    height_native, width_native = owners.shape
    pairs = ((0, 1), (0, 2), (1, 2))
    fields = {}
    for axis, (first, second) in enumerate(NEIGHBORS):
        a, b = owners[first], owners[second]
        rows, cols = np.nonzero((a >= 0) & (b >= 0) & (a != b))
        p, q = a[rows, cols], b[rows, cols]
        sign = np.where(p < q, 1, -1)
        first_rgb = rgb[first][rows, cols].astype(np.float32)
        second_rgb = rgb[second][rows, cols].astype(np.float32)
        delta = np.clip((first_rgb - second_rgb) * sign[:, None], -32, 32)
        y = np.minimum(height - 1, ((rows + .5) * height / height_native).astype(np.int32))
        x = np.minimum(width - 1, ((cols + .5) * width / width_native).astype(np.int32))
        cell = y * width + x
        for lo, hi in pairs:
            use = (np.minimum(p, q) == lo) & (np.maximum(p, q) == hi)
            count = np.bincount(cell[use], minlength=width * height).astype(np.float32).reshape(height, width)
            support = cv2.GaussianBlur(count, (0, 0), 2.2)
            estimate = []
            for channel in range(3):
                sums = np.bincount(cell[use], weights=delta[use, channel], minlength=width * height)
                smooth = cv2.GaussianBlur(sums.astype(np.float32).reshape(height, width), (0, 0), 2.2)
                estimate.append(smooth / np.maximum(support, 1e-6))
            fields[axis, lo, hi] = np.stack(estimate, axis=-1), support > .08
    return fields


def gradient_constraints(owners, observations, validity, measured, scale):
    photographed = owners >= 0
    coobserved = [lowpass(color, mask) for color, mask in zip(observations, validity)]
    boundaries = np.zeros(owners.shape, dtype=bool)
    edges = []
    for axis, (first, second) in enumerate(NEIGHBORS):
        present = photographed[first] & photographed[second]
        a, b = owners[first], owners[second]
        boundary = present & (a != b)
        observed = np.zeros((*boundary.shape, 3), dtype=np.float32)
        votes = np.zeros(boundary.shape, dtype=np.float32)
        for color, valid in zip(coobserved, validity):
            both = boundary & valid[first] & valid[second]
            gradient = color[first] - color[second]
            # A co-observed hairline or lid edge supplies a real photograph
            # gradient. A much stronger gradient is a poor leveling target.
            both &= np.max(np.abs(gradient), axis=2) <= 26
            observed[both] += gradient[both]
            votes[both] += 1
        jump = np.zeros_like(observed)
        trusted = np.zeros_like(boundary)
        for lo, hi in ((0, 1), (0, 2), (1, 2)):
            delta, support = measured[axis, lo, hi]
            same_pair = (np.minimum(a, b) == lo) & (np.maximum(a, b) == hi) & support[first]
            jump[same_pair] = delta[first][same_pair] * np.where(a[same_pair] < b[same_pair], 1, -1)[:, None]
            trusted |= same_pair
        agreed = boundary & (votes > 0) & trusted
        target = observed / np.maximum(votes[..., None], 1) * scale[axis] - jump
        target = np.clip(target, -MAX_RGB_OFFSET, MAX_RGB_OFFSET)
        target[~agreed] = 0
        boundaries[first] |= agreed
        boundaries[second] |= agreed
        edges.append((first, second, present, agreed, target))
    return boundaries, edges


def solve_offsets(active, edges):
    index = np.full(active.shape, -1, dtype=np.int32)
    index[active] = np.arange(active.sum(), dtype=np.int32)
    n = int(active.sum())
    diagonal = np.full(n, .0015, dtype=np.float64)
    rhs = np.zeros((n, 3), dtype=np.float64)
    rows, cols, terms = [], [], []
    for first, second, present, seam, target in edges:
        coupling = np.where(seam, 8., 1.)
        p, q = index[first][present], index[second][present]
        weight = coupling[present]
        correction = weight[:, None] * target[present]
        for upper, sign in ((p, 1), (q, -1)):
            known = upper >= 0
            np.add.at(diagonal, upper[known], weight[known])
            np.add.at(rhs, upper[known], sign * correction[known])
        both = (p >= 0) & (q >= 0)
        rows.extend((p[both], q[both]))
        cols.extend((q[both], p[both]))
        terms.extend((-weight[both], -weight[both]))
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    terms.append(diagonal)
    matrix = sparse.csr_matrix((np.concatenate(terms), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    preconditioner = sparse.diags(1 / diagonal, format="csr")
    result = np.zeros((*active.shape, 3), dtype=np.float32)
    relative = "rtol" if "rtol" in signature(cg).parameters else "tol"
    for channel in range(3):
        field, info = cg(matrix, rhs[:, channel], M=preconditioner, atol=1e-6, maxiter=850, **{relative: 1e-5})
        if info != 0 or not np.all(np.isfinite(field)):
            raise RuntimeError(f"Texture seam screening did not converge for channel {channel}: {info}")
        result[..., channel][active] = np.clip(field, -MAX_RGB_OFFSET, MAX_RGB_OFFSET)
    return result


def boundary_jump(rgb, owners, active):
    """Measure the same fixed owner edges and native texels for both runs."""
    values = []
    for first, second in NEIGHBORS:
        keep = (owners[first] != owners[second]) & (owners[first] >= 0) & (owners[second] >= 0)
        keep &= active[first] & active[second]
        if keep.any():
            difference = rgb[first][keep].astype(np.int16) - rgb[second][keep]
            values.append(np.abs(difference).mean(axis=1))
    if not values:
        return None, 0
    return np.concatenate(values), sum(len(value) for value in values)


def apply_seam_leveling(color, owners, observations, validity):
    """Apply screened low-frequency offsets, leaving owner IDs and detail intact."""
    native_h, native_w = owners.shape
    w, h = control_size(native_w, native_h)
    labels = cv2.resize(owners, (w, h), interpolation=cv2.INTER_NEAREST)
    photographed = labels >= 0
    measured = native_source_jumps(color, owners, w, h)
    boundaries, edges = gradient_constraints(labels, observations, validity, measured, (w / native_w, h / native_h))
    if not boundaries.any():
        return {"applied": False, "reason": "No co-observed source transitions"}
    distance = cv2.distanceTransform((~boundaries).astype(np.uint8), cv2.DIST_L2, 5)
    border = cv2.distanceTransform(photographed.astype(np.uint8), cv2.DIST_L2, 5)
    band = min(w, h) * .12
    active = photographed & (distance < band) & (border > 2.)
    if not active.any():
        return {"applied": False, "reason": "Source transitions coincide with the photographed silhouette"}
    result = solve_offsets(active, edges)
    edge_taper = np.clip((border - 2.) / 5, 0, 1)
    seam_taper = np.clip((band - distance) / (band * .5), 0, 1)
    result *= (edge_taper * seam_taper)[..., None]
    # Ramp native correction in dark hair rather than lifting its color with
    # an additive luminance inferred from adjacent skin.
    candidate = color.copy()
    native_active = cv2.resize(
        (active & (distance < 3)).astype(np.uint8), (native_w, native_h), interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    before, count = boundary_jump(color, owners, native_active)
    masks = [(labels == camera).astype(np.float32) for camera in range(len(observations))]
    fields = [result * mask[..., None] for mask in masks]
    maximum_applied = 0
    adjusted = 0
    for top in range(0, native_h, 128):
        bottom = min(top + 128, native_h)
        x, y = np.meshgrid((np.arange(native_w, dtype=np.float32) + .5) * w / native_w - .5,
                           (np.arange(top, bottom, dtype=np.float32) + .5) * h / native_h - .5)
        field = np.zeros((bottom - top, native_w, 3), dtype=np.float32)
        block = np.s_[top:bottom]
        use = owners[block] >= 0
        for camera, (owned_field, mask) in enumerate(zip(fields, masks)):
            owned = owners[block] == camera
            if not owned.any():
                continue
            offset = cv2.remap(owned_field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            weight = cv2.remap(mask, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # Color increments on either side of a seam get interpolated
            # within their own source label, through to the original texel.
            field[owned] = offset[owned] / np.maximum(weight[owned, None], .25)
        dark = np.clip((color[block].max(axis=2).astype(np.float32) - 22.) / 48., 0, 1)
        candidate[block][use] = np.rint(np.clip(color[block][use] + field[use] * dark[use, None], 0, 255)).astype(np.uint8)
        delta = np.abs(candidate[block].astype(np.int16) - color[block]).max(axis=2)
        maximum_applied = max(maximum_applied, int(delta.max()))
        adjusted += int(np.count_nonzero(delta))
    after, _ = boundary_jump(candidate, owners, native_active)
    p90 = lambda samples: float(np.quantile(samples, .9))
    accepted = before is not None and float(after.mean()) < float(before.mean()) and p90(after) <= p90(before) + 1e-6
    if accepted:
        color[:] = candidate
    return {
        "method": "V3-inspired seam-local screened gradient correction",
        "applied": bool(accepted),
        "control_wh": [w, h],
        "control_solve_pixels": int(active.sum()),
        "coobserved_boundary_control_pixels": int(boundaries.sum()),
        "fixed_native_owner_edge_count": count,
        "fixed_owner_edge_rgb_mean_before": float(before.mean()) if before is not None else None,
        "fixed_owner_edge_rgb_mean_after_candidate": float(after.mean()) if after is not None else None,
        "fixed_owner_edge_rgb_p90_before": p90(before) if before is not None else None,
        "fixed_owner_edge_rgb_p90_after_candidate": p90(after) if after is not None else None,
        "max_absolute_rgb_correction_bound": MAX_RGB_OFFSET,
        "max_observed_rgb_correction": maximum_applied if accepted else 0,
        "adjusted_native_texels": adjusted if accepted else 0,
        "photo_labels_preserved": True,
    }
