"""Regularize the exposed jaw and ear boundary in the existing angular chart."""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from beining_display_crown import clip_surface
from mesh_topology import edge_counts
from reconstruction_kernels import make_mesh, rasterize, smoothstep
from texture_head_case9 import project


def signed_distance(mask):
    return ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)


def fit_boundary(domain, yaw, pitch):
    """Bridge small notches and remove narrow tabs in chart space."""
    height, width = domain.shape
    lower = smoothstep(pitch, 11., 24.)
    sides = smoothstep(np.abs(yaw), 74., 105.) * smoothstep(pitch, -27., -11.)
    weight = np.maximum(lower, sides)
    rear = smoothstep(np.abs(yaw), 95., 122.)
    raw = signed_distance(domain)
    foreground = domain.astype(np.uint8)

    def kernel(horizontal, vertical):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (
            2 * max(1, round(horizontal * width)) + 1,
            2 * max(1, round(vertical * height)) + 1,
        ))

    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel(.019, .028))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel(.012, .022))
    side_opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel(.022, .032))
    sigma = max(1., .004 * width)
    jaw = ndimage.gaussian_filter(signed_distance(opened > 0), sigma)
    ear = ndimage.gaussian_filter(signed_distance(side_opened > 0), sigma)
    return raw, raw + weight * ((1 - rear) * jaw + rear * ear - raw), weight


def silhouette_support(vertices, faces, samples, front, face_width):
    """Find protrusions that are thin or disconnected in a side or underside projection."""
    local = vertices @ front[:3, :3].T + front[:3, 3]
    span = np.ptp(local[:, 1])
    center = np.median(local, axis=0) + [0, 0, .08 * span]
    frame = (760, 760)
    focal = 1470.
    intrinsics = np.array([[focal, 0, 380.], [0, focal, 380.], [0, 0, 1.]])
    signed = np.full(len(samples), np.inf)
    for yaw, pitch in ((-77, -4), (77, -4), (-49, -41), (49, -41), (0, -38)):
        yaw, pitch = np.deg2rad([yaw, pitch])
        axis = np.array([-np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
        right = np.cross([0, 1, 0], axis)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = [right, np.cross(axis, right), axis]
        distance = 2.85 * span
        pose[:3, 3] = -pose[:3, :3] @ (center - distance * axis)
        pose = pose @ front
        uv, depth = project(vertices, intrinsics, pose)
        ids, _, _, _, _ = rasterize(uv.astype(np.float32), faces, *frame, depth.astype(np.float32))
        silhouette = ndimage.binary_fill_holes(ids >= 0).astype(np.uint8)
        radius = max(3, round(.027 * focal * face_width / distance))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        opened = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, kernel)
        groups, _ = ndimage.label(opened)
        area = np.bincount(groups.ravel(), minlength=2)
        area[0] = 0
        if area.max() == 0:
            continue
        dominant = groups == area.argmax()
        distance_field = ndimage.gaussian_filter(signed_distance(dominant), 1.4)
        pos, _ = project(samples, intrinsics, pose)
        score = ndimage.map_coordinates(distance_field, pos.T[::-1], order=1, mode="nearest")
        signed = np.minimum(signed, score + 1.8)
    return signed


def fair_outline(mesh, geometry, camera, photograph_support):
    """Remesh an antialiased open rim and continue local surface depth into small gaps.

    UVs and vertex positions inside the observed chart use the existing piecewise
    linear surface. Only the lower and lateral collar can move or grow.
    """
    vertices, faces, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    front = np.asarray(camera["world_to_camera"])
    pivot = np.asarray(geometry["pivot_in_front_camera"])
    lower, upper = np.deg2rad(geometry["angular_limits_degrees"])
    width, height = geometry["angular_grid_wh"]
    # Sample the existing triangles, including subcell intersections produced by trim.
    scale = 2
    size = np.array([scale * (width - 1) + 1, scale * (height - 1) + 1])
    chart = (uv * [1, -1] + [-.025, .975]) * (size - 1) / .95
    ids, a, b, _, _ = rasterize(chart.astype(np.float32), faces, *size, np.empty(0, np.float32))
    domain = ids >= 0
    local = vertices @ front[:3, :3].T + front[:3, 3] - pivot
    face_width = np.ptp(np.quantile(local[:, 0], [.02, .98]))
    samples = np.einsum("ni,nij->nj", np.c_[a[domain], b[domain], 1-a[domain]-b[domain]], local[faces[ids[domain]]])
    xyz = np.zeros((*domain.shape, 3))
    xyz[domain] = samples
    theta, pitch = np.meshgrid(np.linspace(lower[0], upper[0], size[0]),
                               np.linspace(lower[1], upper[1], size[1]))
    direction = np.stack((np.cos(pitch)*np.sin(theta), np.sin(pitch), -np.cos(pitch)*np.cos(theta)), axis=-1)
    raw, fitted, weight = fit_boundary(domain, np.rad2deg(theta), np.rad2deg(pitch))

    # Interpolate from the depth a few cells inside the edge. Blending only the
    # outer collar suppresses its depth spikes while retaining the cheek shape.
    radius = np.linalg.norm(xyz, axis=-1)
    stable = raw > 2.5 * scale
    sigma = 2.7 * scale
    mass = ndimage.gaussian_filter(stable.astype(float), sigma)
    smoothed = ndimage.gaussian_filter(radius * stable, sigma) / np.maximum(mass, 1e-12)
    nearest = tuple(ndimage.distance_transform_edt(~domain, return_distances=False, return_indices=True))
    radius = np.where(domain, radius, radius[nearest])
    estimate = np.where(mass > .015, smoothed, radius)
    estimate = radius + np.clip(estimate - radius, -.024 * face_width, .024 * face_width)
    influence = .43 * weight * (1 - smoothstep(raw, 0., 7.5 * scale))
    collar = direction * estimate[..., None]
    xyz = np.where(domain[..., None], xyz * (1 - influence[..., None]) + collar * influence[..., None],
                   collar)

    # Allow the fitted line to bridge short gaps with a photo projection inside
    # a face mask. Always keep the extension shallow at an occluded edge.
    fitted = np.minimum(fitted, raw + 5. * scale * weight)
    new = (~domain) & (fitted > 0)
    to_world = lambda p: (p + pivot - front[:3, 3]) @ front[:3, :3]
    confirmed = photograph_support(to_world(xyz[new]), direction[new] @ front[:3, :3], False)
    rejected = new.copy()
    rejected[new] = ~confirmed
    fitted[rejected] = np.minimum(fitted[rejected], raw[rejected] + 1.3 * scale)
    # The angular mask can conceal thin patches whose depth makes them stick out
    # in an orbit view. Constrain the near-boundary strip in those projections
    # and retain protrusions only when well corroborated by the capture.
    near_edge = (raw > -1.5*scale) & (raw < 13*scale) & (weight > .75)
    vetted = to_world(xyz[near_edge])
    visual = silhouette_support(vertices, faces, vetted, front, face_width)
    reject = visual < 0
    strong = photograph_support(vetted[reject], direction[near_edge][reject] @ front[:3, :3], True)
    reject[reject] = ~strong
    trimmed = near_edge.copy()
    trimmed[near_edge] = reject
    fitted[trimmed] = np.minimum(fitted[trimmed], visual[reject]*scale*.48)
    regularized = ndimage.gaussian_filter(fitted, .95 * scale)
    field = (fitted + weight * (regularized - fitted))[::scale, ::scale]
    positive = field > 0
    collar_domain = ndimage.binary_dilation(positive, np.ones((3, 3), bool))
    _, triangles, grid_uv = make_mesh(np.ones(field.shape), collar_domain, lower, upper, pivot, front)
    px = np.rint((grid_uv[:, 0] - .025) * (width - 1) / .95).astype(int)
    py = np.rint((.975 - grid_uv[:, 1]) * (height - 1) / .95).astype(int)
    signed = field[py, px]
    signed = np.where(signed > 0, np.maximum(signed, 1e-3), np.minimum(signed, -1e-3))
    vertices, faces, uv, _ = clip_surface(to_world(xyz[py*scale, px*scale]), triangles, grid_uv, signed)
    additions = positive & ~domain[::scale, ::scale]
    return {"vertices": vertices, "faces": faces, "uv": uv}, additions, {
        "boundary_cells_restored": int(additions.sum()),
        "boundary_cells_trimmed": int((domain[::scale, ::scale] & ~positive).sum()),
        "photo_supported_gap_samples": int(confirmed.sum()),
        "orbit_spur_samples_removed": int(trimmed.sum()),
    }


def relax_lower_curve(mesh, geometry):
    """Fair the open rim at even arclength and distribute the motion in the collar."""
    vertices, faces, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    _, edges, _, count, _ = edge_counts(faces)
    edges = edges[count == 1]
    adjacency = {}
    for a, b in edges.tolist():
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if not adjacency or any(len(pair) != 2 for pair in adjacency.values()):
        return 0
    first = next(iter(adjacency))
    loop = [first]
    before, current = first, adjacency[first][0]
    while current != first:
        loop.append(current)
        a, b = adjacency[current]
        before, current = current, b if a == before else a
    if len(loop) != len(adjacency):
        return 0

    loop = np.asarray(loop + [first])
    line = vertices[loop]
    face_width = np.ptp(np.quantile(vertices[:, 0], [.02, .98]))
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    sample_at = np.linspace(0, cumulative[-1], max(8, round(cumulative[-1]/(.003*face_width))), endpoint=False)
    xyz = np.column_stack([np.interp(sample_at, cumulative, line[:, k]) for k in range(3)])
    chart = np.column_stack([np.interp(sample_at, cumulative, uv[loop, k]) for k in range(2)])
    limits = np.asarray(geometry["angular_limits_degrees"])
    yaw, pitch = ((chart*[1, -1] + [-.025, .975])/.95 * (limits[1]-limits[0]) + limits[0]).T
    lower = smoothstep(pitch, 13., 29.)
    side = smoothstep(np.abs(yaw), 77., 108.)*smoothstep(pitch, -23., -8.)
    activity = np.maximum(lower, side)
    displacement = ndimage.gaussian_filter1d(xyz, 4.25, axis=0, mode="wrap") - xyz
    full = np.linalg.norm(displacement, axis=1)
    displacement *= (activity*np.minimum(1, .009*face_width/np.maximum(full, 1e-12)))[:, None]

    grid = np.asarray(geometry["angular_grid_wh"])
    distances, indices = cKDTree(chart*grid).query(uv*grid, k=8)
    radius = .018*grid[0]
    mask = distances[:, 0] < radius
    d = distances[mask]
    log_weight = -.5*(d/1.5)**2
    weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    shift = np.zeros_like(vertices)
    shift[mask] = np.einsum("ij,ijk->ik", weight, displacement[indices[mask]]) / weight.sum(axis=1)[:, None]
    shift[mask] *= (1-smoothstep(distances[mask, 0], 1., radius))[:, None]

    incident = faces[np.any(mask[faces], axis=1)]
    p, q, r = vertices[incident].transpose(1, 0, 2)
    base = np.cross(q-p, r-p)
    threshold = .12*np.sum(base**2, axis=1)
    for _ in range(8):
        moved = vertices + shift
        p, q, r = moved[incident].transpose(1, 0, 2)
        if np.all(np.sum(np.cross(q-p, r-p)*base, axis=1) > threshold):
            mesh["vertices"] = moved
            return int(np.count_nonzero(np.linalg.norm(shift, axis=1) > 1e-10))
        shift *= .65
    return 0
