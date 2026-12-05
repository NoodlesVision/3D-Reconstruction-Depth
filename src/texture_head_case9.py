#!/usr/bin/env python3
"""Bake a head UV atlas directly from the three full-resolution Cross photos."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image

from file_hash import digest
from fuse_head_case9 import frame_mask
from head_texture_seams import apply_seam_leveling, control_size, select_overlap_sources, select_texel_sources
from reconstruction_kernels import primary_normals, rasterize, sample_rgb, smoothstep

VIEWS = ("F", "L", "R")
DEFAULT_GUTTER = 10
UNOBSERVED = (105, 105, 105)
PRODUCTS = ("head.obj", "head.mtl", "head.png", "head_textured.zip", "texture_sources.jpg", "texture_report.json")


@dataclass
class Camera:
    photo: np.ndarray
    low_photo: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray
    mask_distance: np.ndarray
    intrinsics: np.ndarray
    world_to_camera: np.ndarray
    frame_to_native: np.ndarray
    mesh_depth: np.ndarray
    mesh_faces: np.ndarray
    mesh_a: np.ndarray
    mesh_b: np.ndarray


def read_mesh(path):
    with np.load(path, allow_pickle=False) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        faces = data["faces"]
        uv = np.asarray(data["uv"], dtype=np.float64) if "uv" in data else None
        uv_faces = data["uv_faces"] if "uv_faces" in data else faces
    if (
        vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
        or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
        or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)
    ):
        raise ValueError("Expected a finite triangle mesh with vertices and faces")
    if uv is not None and (
        uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all()
        or uv.min() < -1e-6 or uv.max() > 1 + 1e-6
        or uv_faces.shape != faces.shape or uv_faces.dtype.kind not in "iu"
        or uv_faces.min() < 0 or uv_faces.max() >= len(uv)
    ):
        raise ValueError("Native OBJ UVs and their triangle indices must lie in bounds")
    return vertices, faces.astype(np.int32), uv, uv_faces.astype(np.int32)


def read_mask(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    size = (int(document["reference_width"]), int(document["reference_height"]))
    if min(size) < 2:
        raise ValueError("Invalid size in the reference mask record")
    masks = {}
    for view in VIEWS:
        polygon = np.asarray(document["polygons"][view], dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
            raise ValueError(f"Expected a head outline polygon for {view}")
        masks[view] = polygon
    return size, masks


def project(points, intrinsics, extrinsics):
    camera_xyz = points @ extrinsics[:3, :3].T + extrinsics[:3, 3]
    xyz = camera_xyz @ intrinsics.T
    return xyz[:, :2] / np.maximum(xyz[:, 2:3], 1e-8), camera_xyz[:, 2]


def load_camera(view, inference, images, polygons, vertices, faces, native_lowpass=False, *, mask_extension=None):
    photo_path = images / f"{view}_img_cross.jpg"
    prediction = inference / f"{view}.npz"
    with Image.open(photo_path) as source:
        photo = np.asarray(source.convert("RGB"))
    native_height, native_width = photo.shape[:2]

    with np.load(prediction, allow_pickle=False) as data:
        depth = np.asarray(data["depth"], dtype=np.float32)
        conf = np.asarray(data["confidence"], dtype=np.float32)
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
        extrinsics = np.asarray(data["world_to_camera"], dtype=np.float32)
        native_to_frame = np.asarray(data["native_to_frame"], dtype=np.float32)
        valid = np.asarray(data["valid"], dtype=bool) if "valid" in data else np.ones_like(depth, dtype=bool)
        known_size = tuple(
            int(data[key]) if key in data else expected
            for key, expected in zip(("native_width", "native_height"), (native_width, native_height))
        )
    if (
        depth.ndim != 2 or conf.shape != depth.shape or valid.shape != depth.shape
        or known_size != (native_width, native_height) or intrinsics.shape != (3, 3)
        or extrinsics.shape != (4, 4) or native_to_frame.shape != (3, 3)
        or not np.allclose(extrinsics[3], (0, 0, 0, 1))
        or not np.allclose(native_to_frame[2], (0, 0, 1))
        or not np.allclose(intrinsics[2], (0, 0, 1))
        or not np.allclose(extrinsics[:3, :3] @ extrinsics[:3, :3].T, np.eye(3), atol=1e-3)
        or np.linalg.det(extrinsics[:3, :3]) <= 0
    ):
        raise ValueError(f"Inconsistent projection data in {prediction}")
    size, by_view = polygons
    reference_to_native = np.asarray((native_width, native_height)) / size
    native_polygon = (by_view[view] + .5) * reference_to_native - .5
    frame_polygon = native_polygon @ native_to_frame[:2, :2].T + native_to_frame[:2, 2]
    mask = np.zeros_like(depth, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(frame_polygon * 16).astype(np.int32)], 1, shift=4)
    if mask_extension is not None:
        if mask_extension.shape != depth.shape:
            raise ValueError(f"Mismatched depth and texture mask sizes for {view}")
        mask |= mask_extension
    mask_distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    valid &= np.isfinite(depth) & (depth > 0) & np.isfinite(conf) & (conf > 0)
    if not (valid & (mask > 0)).any():
        raise ValueError(f"No usable depth within the {view} head polygon")
    low, high = np.percentile(conf[valid & (mask > 0)], (10, 90))
    confidence = np.where(valid, np.clip((conf - low) / max(high - low, 1e-6), 0, 1), 0)
    depth = np.where(valid, depth, 0)
    frame_xy, camera_z = project(vertices, intrinsics, extrinsics)
    mesh_faces, mesh_a, mesh_b, mesh_z, _ = rasterize(frame_xy, faces, depth.shape[1], depth.shape[0], camera_z)
    if native_lowpass:
        low_photo = cv2.blur(photo, (49, 49), borderType=cv2.BORDER_REFLECT_101)
    else:
        low_size = (max(2, round(native_width / 8)), max(2, round(native_height / 8)))
        low_photo = cv2.resize(photo, low_size, interpolation=cv2.INTER_AREA)
        low_photo = cv2.GaussianBlur(low_photo, (0, 0), 1.8)
    audit = {
        "photo_sha256": digest(photo_path),
        "photo": photo_path.name,
        "photo_wh": [native_width, native_height],
        "prediction_wh": [depth.shape[1], depth.shape[0]],
        "head_mask_pixels": int(mask.sum()),
    }
    return Camera(photo, low_photo, depth, confidence, mask_distance, intrinsics,
                  extrinsics, np.linalg.inv(native_to_frame), mesh_z, mesh_faces, mesh_a, mesh_b), audit


def sample_camera(camera, points, normals, front, strict_depth, relaxed_depth):
    frame_xy, z = project(points, camera.intrinsics, camera.world_to_camera)
    rotation = camera.world_to_camera[:3, :3]
    center = -camera.world_to_camera[:3, 3] @ rotation
    outgoing = center - points
    cosine = (outgoing * normals).sum(axis=1) / np.maximum(np.linalg.norm(outgoing, axis=1), 1e-8)
    height, width = camera.depth.shape
    x, y = frame_xy.T
    in_frame = (x >= -.5) & (x < width - .5) & (y >= -.5) & (y < height - .5)
    xx = np.rint(np.clip(x, 0, width - 1)).astype(np.int32)
    yy = np.rint(np.clip(y, 0, height - 1)).astype(np.int32)
    observed_depth = camera.depth[yy, xx]
    predicted_visibility = (observed_depth > 0) & (z <= observed_depth * (1 + strict_depth))
    visible_mesh = z <= camera.mesh_depth[yy, xx] + np.maximum(z * .008, .001)
    residual = np.abs(z - observed_depth) / np.maximum(observed_depth, 1e-6)
    mask_distance = camera.mask_distance[yy, xx]
    frame_to_native = camera.frame_to_native
    xy = frame_xy @ frame_to_native[:2, :2].T + frame_to_native[:2, 2]
    ph, pw = camera.photo.shape[:2]
    eligible = (
        in_frame & (z > 0) & predicted_visibility & visible_mesh & (mask_distance > 0)
        & (cosine > .035) & (xy[:, 0] >= -.5) & (xy[:, 0] < pw - .5)
        & (xy[:, 1] >= -.5) & (xy[:, 1] < ph - .5)
    )
    confidence = camera.confidence[yy, xx]
    base = (
        np.maximum(cosine, 0) ** 1.8 * (.45 + .55 * confidence)
        * (.20 + .80 * np.clip(mask_distance / 3, 0, 1))
        * np.exp(-residual / strict_depth)
    )
    if front:
        priority = smoothstep(cosine, .28, .65) * (1 - smoothstep(residual, .007, .028))
        base *= 1 + 3 * priority
    strict = np.where(eligible & (residual <= strict_depth), base, 0)
    relaxed = np.where(eligible & (residual <= relaxed_depth), base, 0)
    return xy, strict, relaxed


def surface_points(ids, a, b, vertices, faces, normals):
    corners = faces[ids]
    weights = np.column_stack((a, b, 1 - a - b))
    points = np.einsum("ij,ijk->ik", weights, vertices[corners])
    directions = np.einsum("ij,ijk->ik", weights, normals[corners])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    return points, directions


def bake_rows(ids, a, b, vertices, faces, normals, cameras, strict_depth, relaxed_depth, planned):
    """Choose one high-frequency source per texel and blend local low-frequency light."""
    points, directions = surface_points(ids[ids >= 0], a, b, vertices, faces, normals)
    projections = [
        sample_camera(camera, points, directions, index == 0, strict_depth, relaxed_depth)
        for index, camera in enumerate(cameras)
    ]
    strict = np.column_stack([sample[1] for sample in projections])
    relaxed = np.column_stack([sample[2] for sample in projections])
    strict_found = (strict > 0).any(axis=1)
    scores = np.where(strict_found[:, None], strict, relaxed)
    source, reassigned = select_texel_sources(scores, planned)
    # Preserve the finest original detail from one image. Squared weights
    # limit low-frequency transitions to views with comparable evidence.
    mix = scores ** 2
    mix /= np.maximum(mix.sum(axis=1, keepdims=True), 1e-18)
    high = np.zeros((len(points), 3), np.float32)
    low = np.zeros_like(high)
    for index, camera in enumerate(cameras):
        active = scores[:, index] > 0
        xy = projections[index][0][active]
        ph, pw = camera.photo.shape[:2]
        lh, lw = camera.low_photo.shape[:2]
        low_xy = (xy + .5) * np.array([lw / pw, lh / ph], np.float32) - .5
        low_color = sample_rgb(camera.low_photo, low_xy)
        low[active] += low_color * mix[active, index, None]
        owner = source[active] == index
        high[source == index] = sample_rgb(camera.photo, xy[owner]) - low_color[owner]
    color = np.rint(np.clip(high + low, 0, 255)).astype(np.uint8)
    color[source < 0] = UNOBSERVED
    return color, source, int(strict_found.sum()), reassigned


def photo_recovery_mask(camera, face):
    """Require an interior face pixel and continuous measured depth around it."""
    height, width = camera.depth.shape
    margin = max(2, round(.003 * height))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    face_in_frame = frame_mask(face.astype(np.uint8), np.array(camera.photo.shape[1::-1]),
                               (width, height), np.linalg.inv(camera.frame_to_native))
    interior = cv2.erode(face_in_frame.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    near = cv2.erode(camera.depth, kernel)
    far = cv2.dilate(camera.depth, kernel)
    return (interior & (camera.mask_distance >= margin) & (near > 0)
            & (far - near <= .028 * near) & (camera.confidence >= .10))


def sample_face_recovery(camera, mask, points, normals, strict_depth, relaxed_depth):
    """Recover a photo sample only where the mesh itself is the visible surface."""
    frame_xy, z = project(points, camera.intrinsics, camera.world_to_camera)
    height, width = mask.shape
    in_frame = ((frame_xy >= -.5) & (frame_xy < np.array([width, height]) - .5)).all(axis=1)
    x, y = np.rint(np.clip(frame_xy, 0, (width - 1, height - 1))).astype(np.int32).T
    observed = camera.depth[y, x]
    residual = (z - observed) / np.maximum(observed, 1e-6)
    mesh_depth = camera.mesh_depth[y, x]
    mesh_visible = np.abs(z - mesh_depth) <= np.maximum(z * .008, .001)
    center = -camera.world_to_camera[:3, 3] @ camera.world_to_camera[:3, :3]
    ray = center - points
    cosine = (ray * normals).sum(axis=1) / np.maximum(np.linalg.norm(ray, axis=1), 1e-8)
    xy = frame_xy @ camera.frame_to_native[:2, :2].T + camera.frame_to_native[:2, 2]
    in_photo = ((xy >= 0) & (xy <= np.array(camera.photo.shape[1::-1]) - 1)).all(axis=1)
    eligible = (mask[y, x] & in_frame & in_photo & (z > 0) & mesh_visible & (cosine >= .20)
                & (residual > strict_depth) & (residual <= relaxed_depth))
    score = np.zeros(len(points), dtype=np.float32)
    score[eligible] = (cosine[eligible] ** 1.8 * (.45 + .55 * camera.confidence[y[eligible], x[eligible]])
                       * np.exp(-residual[eligible] / strict_depth))
    return xy, score


def recover_face_photos(color, source, raster, vertices, faces, normals, cameras, face_masks,
                        strict_depth, relaxed_depth):
    """Replace otherwise extrapolated face texels with samples of the original photographs."""
    ids, a, b = raster
    masks = [photo_recovery_mask(camera, face) for camera, face in zip(cameras, face_masks)]
    counts = np.zeros(len(cameras), dtype=np.int64)
    recovered = None
    for top in range(0, len(ids), 40):
        rows = slice(top, top + 40)
        missing = (ids[rows] >= 0) & (source[rows] < 0)
        if not missing.any():
            continue
        points, directions = surface_points(ids[rows][missing], a[rows][missing], b[rows][missing],
                                            vertices, faces, normals)
        projections = [sample_face_recovery(camera, mask, points, directions, strict_depth, relaxed_depth)
                       for camera, mask in zip(cameras, masks)]
        scores = np.column_stack([score for _, score in projections])
        owners, _ = select_texel_sources(scores, None)
        y, x = np.nonzero(missing)
        y += top
        for i, (camera, (xy, _)) in enumerate(zip(cameras, projections)):
            chosen = owners == i
            if chosen.any():
                if recovered is None:
                    recovered = np.zeros(source.shape, dtype=bool)
                color[y[chosen], x[chosen]] = np.rint(sample_rgb(camera.photo, xy[chosen])).astype(np.uint8)
                source[y[chosen], x[chosen]] = i
                recovered[y[chosen], x[chosen]] = True
                counts[i] += int(chosen.sum())
    return dict(zip(VIEWS, counts.tolist())), recovered


def control_observations(size, uv, uv_faces, vertices, faces, normals, cameras, strict_depth, relaxed_depth):
    width, height = size
    xy = np.column_stack((uv[:, 0] * width - .5, (1 - uv[:, 1]) * height - .5)).astype(np.float32)
    ids, a, b, _, _ = rasterize(xy, uv_faces, width, height, np.empty(0, np.float32))
    active = ids >= 0
    corners = faces[ids[active]]
    bary = np.column_stack((a[active], b[active], 1 - a[active] - b[active]))
    points = np.einsum("ij,ijk->ik", bary, vertices[corners])
    directions = np.einsum("ij,ijk->ik", bary, normals[corners])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    observations = []
    scores = np.zeros((*active.shape, len(cameras)), dtype=np.float32)
    for index, camera in enumerate(cameras):
        native_xy, quality, _ = sample_camera(camera, points, directions, index == 0, strict_depth, relaxed_depth)
        scores[active, index] = quality
        valid = scores[..., index] > 0
        rgb = np.zeros((*active.shape, 3), dtype=np.float32)
        rgb[valid] = sample_rgb(camera.photo, native_xy[quality > 0])
        observations.append(rgb)
    return observations, scores


def extend_rgb(color, source, covered, gutter, gap_radius):
    """Pad UV islands and close only tiny gaps between photographic texels."""
    supported = source >= 0
    if gap_radius > 0 and supported.any():
        distance, labels = cv2.distanceTransformWithLabels(
            (~supported).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        small_gaps = (source < 0) & covered & (distance <= gap_radius)
        lookup = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)
        lookup[labels[supported]] = color[supported]
        color[small_gaps] = lookup[labels[small_gaps]]
        del distance, labels, lookup
    else:
        small_gaps = np.zeros_like(covered)
    distance, labels = cv2.distanceTransformWithLabels(
        (~covered).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    margin = ~covered & (distance <= gutter)
    lookup = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)
    lookup[labels[covered]] = color[covered]
    color[margin] = lookup[labels[margin]]
    return int(small_gaps.sum()), int(margin.sum())


def level_lower_photo_boundary(color, source, covered, recovered):
    """Feather the lower-face photo handoff within its observed-to-filled boundary."""
    height, width = covered.shape
    if recovered[round(.70 * height):].sum() < max(16, round(.00005 * width * height)):
        return 0
    top = int(.66 * height)
    crop = color[top:]
    inner = covered[top:]
    size = (width // 4, len(crop) // 4)
    valid = cv2.resize(inner.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    photographed = cv2.resize((source[top:] >= 0).astype(np.float32), size, interpolation=cv2.INTER_AREA) > .52
    kernel = np.ones((3, 3), np.uint8)
    contact = cv2.dilate((photographed & (valid > .3)).astype(np.uint8), kernel) > 0
    contact &= cv2.dilate((~photographed & (valid > .3)).astype(np.uint8), kernel) > 0
    if not contact.any():
        return 0
    distance = cv2.distanceTransform((~contact).astype(np.uint8), cv2.DIST_L2, 5)
    pixels = cv2.resize(crop * inner[..., None], size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def blur(sigma):
        return (cv2.GaussianBlur(pixels, (0, 0), sigma)
                / np.maximum(cv2.GaussianBlur(valid, (0, 0), sigma)[..., None], 1e-5))

    fine = blur(1.25)
    broad = blur(8.)
    vertical = smoothstep(np.linspace(top / height, 1., size[1], dtype=np.float32), .69, .78)[:, None]
    weight = .9 * vertical * (1 - smoothstep(distance, 1.4, 23.))
    tone = (broad - fine).clip(-23, 23) * weight[..., None]
    detail = .72 * vertical * (1 - smoothstep(distance, .65, 2.6))
    native_size = (width, len(crop))
    tone = cv2.resize(tone, native_size, interpolation=cv2.INTER_LINEAR)
    detail = cv2.resize(detail, native_size, interpolation=cv2.INTER_LINEAR)
    active = inner & ((np.abs(tone).max(axis=2) >= .1) | (detail >= .002))
    if not active.any():
        return 0
    local = cv2.resize(fine, native_size, interpolation=cv2.INTER_LINEAR)[active]
    before = crop[active].astype(np.float32)
    after = np.rint(before + tone[active] + detail[active, None] * (local - before)).clip(0, 255).astype(np.uint8)
    crop[active] = after
    return int(np.any(after != before, axis=1).sum())


def complete_chart_color(color, source, covered, gutter, *, recovered=None):
    """Continue neighboring color into unobserved parts of a continuous head chart."""
    filled, _ = extend_rgb(color, source, covered, gutter, np.inf)
    missing = covered & (source < 0)
    if missing.any():
        # Soften the extrapolated color without filtering any photographed texel.
        height, width = covered.shape
        small = (max(1, width // 8), max(1, height // 8))
        tone = cv2.resize(color * covered[..., None], small, interpolation=cv2.INTER_AREA).astype(np.float32)
        support = cv2.resize(covered.astype(np.float32), small, interpolation=cv2.INTER_AREA)
        near = cv2.GaussianBlur(tone, (0, 0), 2.2)
        near /= np.maximum(cv2.GaussianBlur(support, (0, 0), 2.2)[..., None], 1e-4)
        far = cv2.GaussianBlur(tone, (0, 0), 14.)
        far /= np.maximum(cv2.GaussianBlur(support, (0, 0), 14.)[..., None], 1e-4)
        seen = cv2.resize((source >= 0).astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
        distance = cv2.distanceTransform(1 - seen, cv2.DIST_L2, 5)
        fill = near + (far - near) * smoothstep(distance, 4., 26.)[..., None]
        smooth = cv2.resize(fill.clip(0, 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_LINEAR)
        color[missing] = smooth[missing]
        del smooth
    matched = level_lower_photo_boundary(color, source, covered, recovered) if recovered is not None else 0
    color[~covered] = 0
    _, padding = extend_rgb(color, source, covered, gutter, 0)
    return filled, padding, matched


def write_obj(out, vertices, faces, uv, uv_faces, normals, *, name="head"):
    with (out / f"{name}.obj").open("w", encoding="ascii") as obj:
        obj.write(f"mtllib {name}.mtl\n")
        np.savetxt(obj, vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(obj, uv, fmt="vt %.10g %.10g")
        np.savetxt(obj, normals, fmt="vn %.9g %.9g %.9g")
        obj.write("usemtl photographic_atlas\ns 1\n")
        corner_refs = np.stack((faces + 1, uv_faces + 1, faces + 1), axis=2).reshape(-1, 9)
        np.savetxt(obj, corner_refs, fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")


def write_package(out, *, name="head", texture_name="head.png"):
    with ZipFile(out / f"{name}_textured.zip", "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for member in (f"{name}.obj", f"{name}.mtl", texture_name):
            archive.write(out / member, arcname=member,
                          compress_type=ZIP_STORED if member.endswith(".png") else ZIP_DEFLATED)


def write_scene(out, vertices, faces, uv, uv_faces, normals, color, source, *, name="head", texture_name="head.png"):
    write_obj(out, vertices, faces, uv, uv_faces, normals, name=name)
    (out / f"{name}.mtl").write_text(
        f"newmtl photographic_atlas\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd {texture_name}\n",
        encoding="ascii",
    )
    Image.fromarray(color).save(out / texture_name, compress_level=3)
    palette = np.array(
        [[34, 35, 40], UNOBSERVED, (75, 151, 225), (224, 135, 64), (77, 180, 117),
         (193, 118, 204), (210, 145, 211), (173, 123, 189)],
        np.uint8,
    )
    legend_map = Image.fromarray(palette[source + 2])
    legend_map.thumbnail((1050, 1050), Image.Resampling.NEAREST)
    legend_map.save(out / "texture_sources.jpg", quality=92)
    write_package(out, name=name, texture_name=texture_name)


def visible_audit(camera, uv, uv_faces, sources):
    recognized = (camera.mesh_faces >= 0) & (camera.mask_distance > 0)
    triangles = uv_faces[camera.mesh_faces[recognized]]
    a, b = camera.mesh_a[recognized], camera.mesh_b[recognized]
    xy = np.einsum("ij,ijk->ik", np.column_stack((a, b, 1 - a - b)), uv[triangles])
    height, width = sources.shape
    x = np.clip((xy[:, 0] * width).astype(np.int32), 0, width - 1)
    y = np.clip(((1 - xy[:, 1]) * height).astype(np.int32), 0, height - 1)
    labels = sources[y, x]
    return {
        "projected_mesh_pixels_in_head_polygon": int(recognized.sum()),
        "projected_mesh_with_direct_texture_fraction": float((labels >= 0).mean()) if len(labels) else None,
    }


def bake(args, out, *, v3_helper=None):
    vertices, faces, uv, uv_faces = read_mesh(args.mesh)
    if uv is None:
        raise ValueError("V5 requires the angular UV chart from the radial fusion stage")
    geometry = vertices.astype(np.float32)
    normals = primary_normals(geometry, faces)
    polygons = read_mask(args.masks)
    extensions = getattr(args, "mask_extensions", {})
    loaded = [load_camera(view, args.inference, args.images, polygons, geometry, faces, args.native_density,
                          mask_extension=extensions.get(view)) for view in VIEWS]
    cameras = [entry[0] for entry in loaded]
    view_audit = {view: entry[1] for view, entry in zip(VIEWS, loaded)}
    density = None
    if args.native_density:
        from head_atlas_layout import estimate_head_atlas_layout

        projection = {
            view: {
                "intrinsics": camera.intrinsics, "world_to_camera": camera.world_to_camera,
                "native_to_frame": np.linalg.inv(camera.frame_to_native),
                "native_wh": camera.photo.shape[1::-1], "depth": camera.depth,
                "mesh_depth": camera.mesh_depth, "head_mask": camera.mask_distance > 0,
                "confidence": camera.confidence,
            }
            for view, camera in zip(VIEWS, cameras)
        }
        (width, height), density = estimate_head_atlas_layout(
            vertices, faces, uv, uv_faces, projection, gutter=args.gutter, density_quantile=.95,
        )
        inset = args.gutter / np.asarray([width, height], dtype=np.float64)
        uv = np.clip(uv, 0, 1) * (1 - 2 * inset) + inset
        strategy, charts = "native UV with source-derived rectangular dimensions", None
        print(json.dumps({"atlas_wh": [width, height], "source_density": density}), flush=True)
    else:
        width = height = args.resolution
        inset = args.gutter / args.resolution
        uv = np.clip(uv, 0, 1) * (1 - 2 * inset) + inset
        strategy, charts = "native UV with inset", None
    selection = None
    planned = None
    observations = scores = None
    if args.graphcut_seams or (args.seam_leveling and v3_helper is None):
        observations, scores = control_observations(control_size(width, height), uv, uv_faces, geometry,
                                                    faces, normals, cameras, args.strict_depth, args.relaxed_depth)
    if args.graphcut_seams:
        control_plan, selection = select_overlap_sources(observations, scores)
        if selection["applied"]:
            planned = cv2.resize(control_plan, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    xy = np.column_stack((uv[:, 0] * width - .5, (1 - uv[:, 1]) * height - .5)).astype(np.float32)
    ids, bary_a, bary_b, _unused, overlap = rasterize(xy, uv_faces, width, height, np.empty(0, np.float32))
    del _unused
    covered = ids >= 0
    if not covered.any():
        raise ValueError("The UV layout covers no atlas texels")
    if overlap > max(10, int(covered.sum() * .0005)):
        raise ValueError(f"The UV layout has overlapping triangle interiors at {overlap} raster samples")
    color = np.full((height, width, 3), UNOBSERVED, np.uint8)
    source = np.full((height, width), -2, np.int8)
    strict_count = 0
    native_reassigned = 0
    for top in range(0, height, 40):
        block = slice(top, top + 40)
        inside = covered[block]
        if inside.any():
            block_color, block_source, count, reassigned = bake_rows(
                ids[block], bary_a[block][inside], bary_b[block][inside],
                geometry, faces, normals, cameras, args.strict_depth, args.relaxed_depth,
                planned[block][inside] if planned is not None else None,
            )
            color[block][inside] = block_color
            source[block][inside] = block_source
            strict_count += count
            native_reassigned += reassigned
    del planned
    if selection is not None:
        selection["native_pixels_reassigned"] = native_reassigned
        selection["applied"] = native_reassigned > 0
        print(json.dumps({"seam_selection": selection}), flush=True)
    support_count = int((source >= 0).sum())
    if not support_count:
        raise ValueError("No atlas texels passed photo visibility. Check the camera frame, mesh winding, and masks.")
    leveling = None
    if args.seam_leveling:
        if v3_helper is None:
            leveling = apply_seam_leveling(color, source, observations, np.moveaxis(scores > 0, -1, 0))
        else:
            from beining_v3_seams import correct_seams

            del observations, scores
            color, leveling = correct_seams(color, source, (geometry, faces, uv, uv_faces, normals),
                                            (ids, bary_a, bary_b), cameras,
                                            (args.strict_depth, args.relaxed_depth), helper=v3_helper, output_dir=out)
        print(json.dumps({"seam_leveling": leveling}), flush=True)
    harmonization = None
    face_masks = getattr(args, "face_masks", None)
    recovered = None
    recovered_mask = None
    if face_masks is not None:
        from harmonize_head_texture import harmonize_face

        color, harmonization = harmonize_face(color, source, geometry, faces, uv, uv_faces, normals, cameras,
                                              face_masks, (ids, bary_a, bary_b))
        print(json.dumps({"face_harmonization": harmonization}), flush=True)
        recovered, recovered_mask = recover_face_photos(color, source, (ids, bary_a, bary_b), geometry, faces, normals,
                                                       cameras, face_masks, args.strict_depth, args.relaxed_depth)
        print(json.dumps({"recovered_face_photo_texels": recovered}), flush=True)
    for index, view in enumerate(VIEWS):
        view_audit[view].update(visible_audit(cameras[index], uv, uv_faces, source))
    recovered_count = sum(recovered.values()) if recovered is not None else 0
    support_count += recovered_count
    complete = getattr(args, "complete_chart", False)
    del ids, bary_a, bary_b, cameras, loaded
    gap_radius = min(args.gutter, max(1, round(max(width, height) / 512)))
    if complete:
        filled_gaps, padding, matched = complete_chart_color(
            color, source, covered, args.gutter, recovered=recovered_mask,
        )
    else:
        filled_gaps, padding = extend_rgb(color, source, covered, args.gutter, gap_radius)
        matched = 0
    product = {"name": "face", "texture_name": "face_texture.png"} if complete else {}
    write_scene(out, vertices, faces, uv, uv_faces, normals, color, source, **product)
    for index, view in enumerate(VIEWS):
        view_audit[view]["owner_texels"] = int((source == index).sum())
    report = {
        "mesh": args.mesh.name,
        "inference": args.inference.name,
        "head_roi": args.masks.name,
        "vertices": len(vertices),
        "triangles": len(faces),
        "uv_vertices": len(uv),
        "uv_layout": strategy,
        "normals": "Shared per-vertex area-weighted normals, referenced as v/vt/vn",
        "xatlas_charts": charts,
        "atlas_wh": [width, height],
        "source_density": density,
        "gutter_texels": args.gutter,
        "covered_texels": int(covered.sum()),
        "strict_projection_texels": strict_count,
        "relaxed_projection_texels": support_count - strict_count - recovered_count,
        "photographic_projection_texels": support_count,
        "photographic_projection_fraction": support_count / int(covered.sum()),
        "small_gap_padding_texels": filled_gaps if not complete else 0,
        "extrapolated_chart_texels": filled_gaps if complete else 0,
        "small_gap_radius_texels": gap_radius,
        "unobserved_texels_after_padding": (
            int(covered.sum()) - support_count - filled_gaps
        ),
        "atlas_gutter_texels": padding,
        "atlas_interior_overlap_samples": overlap,
        "strict_depth_relative_tolerance": args.strict_depth,
        "relaxed_depth_relative_tolerance": args.relaxed_depth,
        "color_policy": "Native-photo bilinear texel samples, one high-frequency source, confidence-weighted low-frequency color blend",
        "seam_selection": selection,
        "seam_leveling": leveling,
        "source_preview_rgb": {
            "F": [75, 151, 225], "L": [224, 135, 64], "R": [77, 180, 117],
            "unobserved": list(UNOBSERVED),
        },
        "views": view_audit,
    }
    if harmonization is not None:
        report["face_harmonization"] = harmonization
    if recovered is not None:
        report["recovered_face_photo_texels"] = recovered
    if complete and matched:
        report["lower_photo_boundary_tone_texels"] = matched
    (out / "texture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True, help="JSON recording F/L/R head polygons in a reference frame")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=4096)
    parser.add_argument("--native-density", action="store_true",
                        help="Derive rectangular dimensions from native-photo projection density")
    parser.add_argument("--gutter", type=int, default=DEFAULT_GUTTER)
    parser.add_argument("--strict-depth", type=float, default=.040)
    parser.add_argument("--relaxed-depth", type=float, default=.105)
    parser.add_argument("--graphcut-seams", action="store_true", help="Choose photo seams inside similarly supported UV overlap")
    parser.add_argument("--seam-leveling", action="store_true", help="Apply a bounded gradient correction along co-observed source seams")
    args = parser.parse_args()
    if args.resolution < 64 or not 1 <= args.gutter < args.resolution // 8:
        parser.error("Expected atlas resolution ≥ 64 and a positive gutter smaller than one eighth of the atlas")
    if not 0 < args.strict_depth <= args.relaxed_depth < 1:
        parser.error("Expected 0 < strict depth tolerance ≤ relaxed depth tolerance < 1")
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        path = Path(temporary)
        bake(args, path)
        for name in PRODUCTS:
            (path / name).replace(args.output / name)


if __name__ == "__main__":
    main()
