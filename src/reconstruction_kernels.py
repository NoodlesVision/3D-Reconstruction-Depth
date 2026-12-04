"""Numerical kernels for the V5 reconstruction pipeline."""

import numpy as np
from numba import njit


def smoothstep(value, start=0., stop=1.):
    t = np.clip((value - start) / (stop - start), 0, 1)
    return t * t * (3 - 2 * t)


@njit
def rasterize(xy, faces, width, height, camera_z):
    """Rasterize atlas barycentrics or camera depth with reciprocal-Z interpolation."""
    ids = np.full((height, width), -1, np.int32)
    a_field = np.zeros((height, width), np.float32)
    b_field = np.zeros((height, width), np.float32)
    depth = np.full((height, width), np.inf, np.float32)
    camera_pass = len(camera_z) != 0
    overlap = 0
    for triangle in range(len(faces)):
        i, j, k = faces[triangle]
        x0, y0 = xy[i]
        x1, y1 = xy[j]
        x2, y2 = xy[k]
        if camera_pass and min(camera_z[i], camera_z[j], camera_z[k]) <= 1e-5:
            continue
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-8:
            continue
        lo_x = max(0, int(np.ceil(min(x0, x1, x2))))
        hi_x = min(width - 1, int(np.floor(max(x0, x1, x2))))
        lo_y = max(0, int(np.ceil(min(y0, y1, y2))))
        hi_y = min(height - 1, int(np.floor(max(y0, y1, y2))))
        for y in range(lo_y, hi_y + 1):
            for x in range(lo_x, hi_x + 1):
                u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / d
                v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / d
                w = 1 - u - v
                if min(u, v, w) < -1e-6:
                    continue
                if camera_pass:
                    z = 1 / (u / camera_z[i] + v / camera_z[j] + w / camera_z[k])
                    if z < depth[y, x]:
                        depth[y, x] = z
                        ids[y, x] = triangle
                        a_field[y, x] = u * z / camera_z[i]
                        b_field[y, x] = v * z / camera_z[j]
                elif ids[y, x] < 0:
                    ids[y, x] = triangle
                    a_field[y, x] = u
                    b_field[y, x] = v
                elif min(u, v, w, a_field[y, x], b_field[y, x], 1 - a_field[y, x] - b_field[y, x]) > .001:
                    overlap += 1
    return ids, a_field, b_field, depth, overlap


def primary_normals(vertices, faces):
    triangle = vertices[faces]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    result = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(result, faces[:, corner], normal)
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-8)
    return result


@njit
def sample_rgb(photo, xy):
    """Evaluate each uncompressed source photo at floating-point image positions."""
    result = np.empty((len(xy), 3), np.float32)
    height, width = photo.shape[:2]
    for n in range(len(xy)):
        x = min(max(xy[n, 0], 0.), width - 1.)
        y = min(max(xy[n, 1], 0.), height - 1.)
        left, top = int(x), int(y)
        right, bottom = min(left + 1, width - 1), min(top + 1, height - 1)
        dx, dy = x - left, y - top
        for channel in range(3):
            result[n, channel] = (
                (1 - dy) * ((1 - dx) * photo[top, left, channel] + dx * photo[top, right, channel])
                + dy * ((1 - dx) * photo[bottom, left, channel] + dx * photo[bottom, right, channel])
            )
    return result


def backproject_head(depth, valid, conf, edge_distance, inverse_k, world_to_camera, front):
    y, x = np.indices(depth.shape, dtype=np.float32)
    xy = np.stack((x, y, np.ones_like(x)), axis=-1)
    local = (xy @ inverse_k.T) * depth[..., None]
    normals = np.cross(np.gradient(local, axis=1), np.gradient(local, axis=0))
    cosine = np.abs(np.einsum("ijk,ijk->ij", normals, local)) / np.maximum(
        np.linalg.norm(normals, axis=-1) * np.linalg.norm(local, axis=-1), 1e-8,
    )
    confidence = np.clip(conf[valid] / np.median(conf[valid]), .18, 2)
    boundary = .12 + .88 * smoothstep((edge_distance[valid] - 1) / 5)
    quality = confidence * boundary * np.clip(cosine[valid], .14, 1)**1.35
    world = (local[valid] - world_to_camera[:3, 3]) @ world_to_camera[:3, :3]
    return world @ front[:3, :3].T + front[:3, 3], quality


def radial_samples(points, weights, pivot, center, half_width, prefer_front):
    relative = points - pivot
    radius = np.linalg.norm(relative, axis=1)
    theta = np.arctan2(relative[:, 0], -relative[:, 2])
    beta = np.arcsin(relative[:, 1] / radius)
    direction = np.asarray(center) - pivot
    yaw = np.arctan2(direction[0], -direction[2])
    # The chart ends behind the ears and stays clear of the back-side seam.
    use = (np.abs(theta) < np.deg2rad(135)) & (np.abs(beta) < np.deg2rad(87))
    use &= (radius > .20 * half_width) & (radius < 2.8 * half_width)
    quality = weights * np.exp(-.5 * ((theta - yaw) / .85)**2)
    if prefer_front:
        quality *= 1 + 3.5 * np.exp(-(theta / .72)**4)
    return np.column_stack((theta[use], beta[use])), radius[use], quality[use]


def radial_bins(angles, radii, quality, lower, upper, width, height):
    pixel = (angles - lower) / (upper - lower) * [width - 1, height - 1]
    x, y = np.rint(pixel).astype(np.int32).T
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    index = y[valid] * width + x[valid]
    shape = height, width
    count = np.bincount(index, minlength=width * height).reshape(shape)
    weight = np.bincount(index, weights=quality[valid], minlength=width * height).reshape(shape)
    weighted_radii = np.bincount(index, weights=quality[valid] * radii[valid],
                                 minlength=width * height).reshape(shape)
    return count, weight, weighted_radii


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
