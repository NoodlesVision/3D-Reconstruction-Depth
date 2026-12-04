"""Project and compare texture bakes in shared camera views."""


import cv2
import numpy as np
from PIL import Image, ImageDraw

from texture_head_case9 import project, rasterize, sample_rgb


def mip_chain(image):
    levels = [image]
    while min(levels[-1].shape[:2]) > 64:
        h, w = levels[-1].shape[:2]
        levels.append(cv2.resize(levels[-1], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA))
    return levels


def filtered_render(levels, pixels, visible, charts=None):
    """Use the local pixel footprint for both the UV render and the photographic reference."""
    dx, dy = np.gradient(pixels, axis=(1, 0))
    if charts is not None:
        # A screen neighbour on a different UV island is not a GPU derivative
        # on this triangle. Use the same-chart, one-sided footprint at the rim.
        for axis, gradient in ((1, dx), (0, dy)):
            coords, ids, target = (np.swapaxes(a, 0, axis) for a in (pixels, charts, gradient))
            right = np.zeros_like(ids, bool)
            right[:-1] = ids[:-1] == ids[1:]
            left = np.zeros_like(ids, bool)
            left[1:] = right[:-1]
            diff = coords[1:]-coords[:-1]
            one = (right & ~left)[:-1]
            target[:-1][one] = diff[one]
            one = (left & ~right)[1:]
            target[1:][one] = diff[one]
            target[~(left | right)] = 0
    footprint = np.maximum(np.linalg.norm(dx, axis=2), np.linalg.norm(dy, axis=2))
    lod = np.clip(np.log2(np.maximum(footprint[visible], 1)), 0, len(levels) - 1)
    sample = np.zeros((len(lod), 3), np.float32)
    xy = pixels[visible]
    for level, image in enumerate(levels):
        weight = np.maximum(1 - np.abs(lod - level), 0)
        use = weight > 0
        if use.any():
            ratio = np.array(image.shape[1::-1]) / levels[0].shape[1::-1]
            sample[use] += weight[use, None] * sample_rgb(image, (xy[use] + .5) * ratio - .5)
    canvas = np.full((*visible.shape, 3), 34, np.uint8)
    canvas[visible] = np.rint(sample).clip(0, 255).astype(np.uint8)
    return canvas


def screen_surface(vertices, faces, uv, uv_faces, wh, camera, size, *, front_only=False):
    p, z = project(vertices, np.asarray(camera["intrinsics"]), np.asarray(camera["world_to_camera"]))
    if front_only:
        corners = p[faces]
        facing = np.flatnonzero(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]) < 0)
    ids, a, b, depth, _ = rasterize(p.astype(np.float32), faces[facing] if front_only else faces, *size, z.astype(np.float32))
    visible = ids >= 0
    if front_only:
        ids[visible] = facing[ids[visible]]
    bary = np.column_stack((a[visible], b[visible], 1 - a[visible] - b[visible]))
    tex = np.einsum("ni,nij->nj", bary, uv[uv_faces[ids[visible]]])
    xy = np.zeros((*ids.shape, 2), np.float32)
    xy[visible] = (tex * [1, -1] + [0, 1]) * wh - .5
    world = np.einsum("ni,nij->nj", bary, vertices[faces[ids[visible]]])
    return ids, xy, world, depth


def mean_abs(value, mask):
    return float(np.abs(value[mask]).mean())


def compare(photo, renders, mask):
    photo = photo.astype(np.float32)
    if not mask.any():
        raise ValueError("The fixed review region has no visible pixels")
    metrics = {"pixels": int(mask.sum()), "rgb_mae": [], "band_residual": [], "detail_correlation": []}
    blur = lambda im, sigma: cv2.GaussianBlur(im, (0, 0), sigma)
    detail = (blur(photo, .8) - blur(photo, 2.5))[mask]
    for image in renders:
        image = image.astype(np.float32)
        error = image - photo
        metrics["rgb_mae"].append(mean_abs(error, mask))
        metrics["band_residual"].append(mean_abs(blur(error, 2) - blur(error, 16), mask))
        measured = (blur(image, .8) - blur(image, 2.5))[mask]
        correlation = np.corrcoef(detail.ravel(), measured.ravel())[0, 1]
        if not np.isfinite(correlation):
            raise ValueError("Reference region has no measurable detail")
        metrics["detail_correlation"].append(float(correlation))
    return metrics


def transition_check(photo, renders, labels, region):
    values = [[], []]
    for axis in (0, 1):
        labels_y = np.swapaxes(labels, axis, 0)
        mask_y = np.swapaxes(region, axis, 0)
        a, b = labels_y[:-1], labels_y[1:]
        boundary = (a != b) & (a > 0) & (b > 0) & mask_y[:-1] & mask_y[1:]
        for out, image in zip(values, renders):
            residual = np.swapaxes(image.astype(np.float32) - photo, axis, 0)
            out.append(np.abs(residual[1:][boundary] - residual[:-1][boundary]).mean(axis=1))
    samples = [np.concatenate(v) for v in values]
    return {"pixel_pairs": len(samples[0]),
            "gradient_error_p90": [float(np.percentile(v, 90)) for v in samples] if len(samples[0]) else None}


def save_panels(panels, path, labels=("V4", "V5", "Photo reference")):
    pw = 320
    heights = [round(row[0].shape[0] * pw / row[0].shape[1]) for _, row in panels]
    contact = Image.new("RGB", (pw * len(labels), sum(h + 24 for h in heights)), (31, 39, 47))
    draw = ImageDraw.Draw(contact)
    yy = 0
    for (view, row), ph in zip(panels, heights):
        for i, (name, image) in enumerate(zip(labels, row)):
            draw.text((i * pw + 5, yy + 5), f"{view} / {name}", fill="white")
            contact.paste(Image.fromarray(image).resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, yy + 24))
        yy += 24 + ph
    contact.save(path)
