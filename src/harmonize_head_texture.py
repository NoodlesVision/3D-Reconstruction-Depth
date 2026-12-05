"""Rebake photographed overlaps with one detail source and multiscale exposure matching."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve

from anchor_front_head_texture import feature_flags, remap_field
from head_texture_seams import select_overlap_sources
from texture_head_case9 import (
    VIEWS, load_camera, primary_normals, rasterize, read_mask, read_mesh, sample_camera,
    sample_rgb, smoothstep, write_package,
)


@dataclass
class PhotoBand:
    fine: np.ndarray
    tone: np.ndarray
    trust: np.ndarray
    detail: np.ndarray


def spread(image, sigma):
    """Low-pass a field, not the native detail. Area reduction keeps wide filters cheap."""
    h, w = image.shape[:2]
    divisor = max(1, int(sigma / 3))
    if divisor == 1:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    small = cv2.resize(image, (max(1, round(w / divisor)), max(1, round(h / divisor))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / divisor)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def normalized_blur(value, mask, sigma):
    weight = spread(mask, sigma)
    if value.ndim == 3:
        return spread(value * mask[..., None], sigma) / np.maximum(weight[..., None], 1e-6)
    return spread(value * mask, sigma) / np.maximum(weight, 1e-6)


def continue_exposure(bias, interior):
    """Interpolate boundary exposure through an overlap; do not anchor it to the old seam."""
    h, w = interior.shape
    small_wh = (max(3, (w + 2) // 3), max(3, (h + 2) // 3))
    field = cv2.resize(bias, small_wh, interpolation=cv2.INTER_AREA)
    active = cv2.resize(interior.astype(np.float32), small_wh, interpolation=cv2.INTER_AREA) > .95
    active[[0, -1]] = False
    active[:, [0, -1]] = False
    y, x = np.nonzero(active)
    if not len(y):
        return bias
    index = np.full(active.shape, -1, np.int32)
    row = np.arange(len(y))
    index[y, x] = row
    rhs = np.zeros((len(row), 3), np.float64)
    rows, cols = [], []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = y + dy, x + dx
        neighbors = index[ny, nx]
        free = neighbors >= 0
        rows.append(row[free])
        cols.append(neighbors[free])
        rhs[~free] += field[ny[~free], nx[~free]]
    off_diag = np.concatenate(rows)
    laplacian = sparse.csc_matrix((-np.ones(len(off_diag)), (off_diag, np.concatenate(cols))),
                                  shape=(len(row), len(row))) + 4 * sparse.eye(len(row), format="csc")
    solution = spsolve(laplacian, np.column_stack((rhs, np.ones(len(row)))))
    solved, response = solution[:, :3], solution[:, 3]
    # Match the mean measured exposure of each connected patch without importing
    # its old interior stripe. The correction vanishes on its boundary.
    _, components = cv2.connectedComponents(active.astype(np.uint8), connectivity=4)
    group = components[y, x] - 1
    mass = np.bincount(group, weights=response)
    for channel in range(3):
        error = np.bincount(group, weights=field[y, x, channel] - solved[:, channel])
        solved[:, channel] += response * (error / mass)[group]
    if not np.isfinite(solved).all():
        raise RuntimeError("Photographic boundary exposure solve failed")
    change = np.zeros_like(field)
    change[y, x] = solved - field[y, x]
    return bias + cv2.resize(change, (w, h), interpolation=cv2.INTER_LINEAR)


def source_boundary(labels):
    boundary = np.zeros_like(labels, dtype=bool)
    for axis in (0, 1):
        source = np.swapaxes(labels, axis, 0)
        edge = (source[1:] >= 0) & (source[:-1] >= 0) & (source[1:] != source[:-1])
        target = np.swapaxes(boundary, axis, 0)
        target[1:] |= edge
        target[:-1] |= edge
    return boundary


def photo_bands(base, colors, quality, frontal_preference, previous_front, *, allow_empty=False):
    """A native detail owner and a common, slowly varying exposure for each UV location."""
    h, w = base.shape[:2]
    unit = max(h, w) / 1536
    sigmas = [max(.8, unit * size) for size in (1.5, 6, 16, 44)]
    masks = [(quality[..., i] > 0).astype(np.float32) for i in range(len(colors))]
    scores = np.zeros_like(quality)
    trust = []
    levels = []
    for i, (color, mask) in enumerate(zip(colors, masks)):
        clearance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        edge = smoothstep(clearance, 1., max(3., 7 * unit))
        trust.append(edge)
        scores[..., i] = normalized_blur(quality[..., i], mask, sigmas[1]) * edge
        levels.append([normalized_blur(color - base, mask, sigma) for sigma in sigmas])
    scores[..., 0] *= 1 + 3 * frontal_preference
    corrected = [np.ascontiguousarray(np.clip(color - bands[-1], 0, 255), dtype=np.float32)
                 for color, bands in zip(colors, levels)]
    cut, selection = select_overlap_sources(corrected, scores)
    owner = scores.argmax(axis=-1).astype(np.int8)
    owner[cut >= 0] = cut[cut >= 0]
    owner[scores.max(axis=-1) <= 0] = -1

    overlap = ((scores > .05 * scores.max(axis=-1, keepdims=True)).sum(axis=-1) >= 2)
    if not overlap.any():
        if allow_empty:
            return owner, [], {"applied": False, "reason": "No co-observed face for exposure matching"}
        raise ValueError("No co-observed head surface suitable for texture harmonization")
    previous_scores = quality.copy()
    previous_scores[..., 0] = previous_front
    ordered = np.sort(previous_scores, axis=-1)
    previous_owner = np.where(ordered[..., -1] > 0, previous_scores.argmax(axis=-1), -1)
    previous_boundary = source_boundary(previous_owner)
    disputed = previous_boundary | (overlap & ((owner != previous_owner) | (ordered[..., -2] >= .45 * ordered[..., -1])))
    distance = cv2.distanceTransform((~disputed).astype(np.uint8), cv2.DIST_L2, 5)
    collar = 1 - smoothstep(distance, max(2., 30 * unit), max(4., 82 * unit))
    # Keep an already faithful frontal observation at a new ownership edge.
    # Its influence ends smoothly on the side; it cannot anchor an oblique cheek.
    front_error = normalized_blur(np.abs(colors[0] - base).mean(axis=-1), masks[0], sigmas[1])
    front_match = (1 - smoothstep(front_error, 5., 18.)) * trust[0] * frontal_preference
    front_distance = cv2.distanceTransform((owner != 0).astype(np.uint8), cv2.DIST_L2, 5)
    edge_radius = max(sigmas[1] + 1, sigmas[2])
    collar *= 1 - spread(front_match, sigmas[1]) * (1 - smoothstep(front_distance, sigmas[1], edge_radius))
    result = []
    for i, (bands, edge) in enumerate(zip(levels, trust)):
        bands[-1] = continue_exposure(bands[-1], (owner == i) & overlap & (edge * collar > .95))
        interior = cv2.distanceTransform((owner == i).astype(np.uint8), cv2.DIST_L2, 5)
        detail = smoothstep(interior, max(1., 1.5 * unit), max(2., 6 * unit))
        result.append(PhotoBand(bands[0], np.zeros_like(base), edge * collar, edge * collar * detail))
    for level, sigma in enumerate(sigmas[:-1]):
        weights = np.stack([spread((owner == i).astype(np.float32), sigma) * trust[i]
                            for i in range(len(colors))], axis=-1)
        weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-6)
        for i, bands in enumerate(levels):
            result[i].tone += weights[..., i, None] * (bands[level] - bands[level + 1])
    # Where the old photograph is continuous, carry only smooth exposure across
    # a new source transition. Do not keep old detail at the actual old seam.
    old_distance = cv2.distanceTransform((~previous_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    new_distance = cv2.distanceTransform((~source_boundary(owner)).astype(np.uint8), cv2.DIST_L2, 5)
    smooth_collar = smoothstep(old_distance, sigmas[1], edge_radius) * (
        1 - smoothstep(new_distance, sigmas[1], 2 * sigmas[1])
    )
    for band in result:
        low = normalized_blur(band.tone, band.trust, sigmas[2])
        band.tone += (low - band.tone) * smooth_collar[..., None]
        band.detail *= 1 - smooth_collar
    return owner, result, selection


def atlas_raster(uv, uv_faces, width, height):
    xy = ((uv * [1, -1] + [0, 1]) * [width, height] - .5).astype(np.float32)
    ids, a, b, _, _ = rasterize(xy, uv_faces, width, height, np.empty(0, np.float32))
    return ids, a, b


def surface_samples(ids, a, b, active, vertices, faces, normals):
    corners = faces[ids[active]]
    weights = np.column_stack((a[active], b[active], 1 - a[active] - b[active]))
    points = np.einsum("ni,nij->nj", weights, vertices[corners])
    directions = np.einsum("ni,nij->nj", weights, normals[corners])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    return points, directions


def facial_sample(camera, face, native_xy):
    scale = np.asarray(face.shape[::-1]) / camera.photo.shape[1::-1]
    x, y = np.rint((native_xy + .5) * scale - .5).astype(np.int32).T
    return face[y.clip(0, face.shape[0] - 1), x.clip(0, face.shape[1] - 1)]


def control_plan(atlas, vertices, faces, uv, uv_faces, crown, normals, cameras, profile,
                 *, face_masks=None, photographed=None):
    h, w = atlas.shape[:2]
    scale = min(1., 1536 / max(w, h))
    wh = (round(scale * w), round(scale * h))
    ids, a, b = atlas_raster(uv, uv_faces, *wh)
    active = (ids >= 0) & ~crown[np.maximum(ids, 0)]
    if photographed is not None:
        active &= cv2.resize(photographed.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST_EXACT) > 0
    points, directions = surface_samples(ids, a, b, active, vertices, faces, normals)
    base = cv2.resize(atlas, wh, interpolation=cv2.INTER_AREA).astype(np.float32)
    colors, scores = [], np.zeros((*ids.shape, len(cameras)), np.float32)
    frontal_preference = np.zeros(ids.shape, np.float32)
    for i, camera in enumerate(cameras):
        xy, confidence, _ = sample_camera(camera, points, directions, False, .040, .105)
        if face_masks is not None:
            confidence *= facial_sample(camera, face_masks[i], xy)
        ok = confidence > 0
        scores[active, i] = confidence
        small = cv2.resize(camera.photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ratio = np.array(small.shape[1::-1]) / camera.photo.shape[1::-1]
        color = np.zeros_like(base)
        color[scores[..., i] > 0] = sample_rgb(small, (xy[ok] + .5) * ratio - .5)
        colors.append(color)
        if i == 0:
            previous_front = np.zeros(ids.shape, np.float32)
            old_quality = sample_camera(camera, points, directions, True, .040, .105)[1]
            previous_front[active] = np.where(ok, old_quality, 0)
            rotation = camera.world_to_camera[:3, :3]
            ray = -camera.world_to_camera[:3, 3] @ rotation - points
            facing = np.einsum("ni,ni->n", ray, directions) / np.maximum(np.linalg.norm(ray, axis=1), 1e-8)
            # Prefer the frontal photograph on forward-facing surfaces, not on oblique cheeks.
            preference = smoothstep(facing, .71, .91)
            if profile is not None and len(xy):
                _, feature_weight, _ = feature_flags(camera, profile)
                transform = np.linalg.inv(camera.frame_to_native)
                features = remap_field(feature_weight, xy @ transform[:2, :2].T + transform[:2, 2])
                preference = np.maximum(features, preference)
            frontal_preference[active] = preference
    return photo_bands(base, colors, scores, frontal_preference, previous_front, allow_empty=face_masks is not None)


def render_native(atlas, vertices, faces, uv, uv_faces, crown, normals, cameras, owner, bands,
                  *, raster=None, face_masks=None, photographed=None):
    h, w = atlas.shape[:2]
    ch, cw = owner.shape
    ids, a, b = raster if raster is not None else atlas_raster(uv, uv_faces, w, h)
    result = atlas.copy()
    provenance = np.zeros((h, w), np.uint8)
    detail_counts = np.zeros(len(cameras), np.int64)
    changed = 0
    for top in range(0, h, 64):
        stop = min(top + 64, h)
        rows = np.s_[top:stop]
        y, x = np.indices((stop - top, w), dtype=np.float32)
        x = (x + .5) * cw / w - .5
        y = (y + top + .5) * ch / h - .5
        chosen = cv2.remap(owner, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        active = (ids[rows] >= 0) & (chosen >= 0) & ~crown[np.maximum(ids[rows], 0)]
        if photographed is not None:
            active &= photographed[rows]
        if not active.any():
            continue
        points, directions = surface_samples(ids[rows], a[rows], b[rows], active, vertices, faces, normals)
        yy, xx = np.nonzero(active)
        source = chosen[active]
        previous = atlas[rows][active].astype(np.float32)
        delta = np.zeros_like(previous)
        for i, (camera, band) in enumerate(zip(cameras, bands)):
            trust = cv2.remap(band.trust, x, y, cv2.INTER_LINEAR)[active]
            take = np.flatnonzero(trust > 0)
            if not len(take):
                continue
            xy, score, _ = sample_camera(camera, points[take], directions[take], False, .040, .105)
            good = score > 0
            if face_masks is not None:
                good &= facial_sample(camera, face_masks[i], xy)
            take, xy = take[good], xy[good]
            tone = cv2.remap(band.tone, x, y, cv2.INTER_LINEAR)[active][take]
            delta[take] += tone * trust[take, None]
            detail = source[take] == i
            select = take[detail]
            if len(select):
                amount = cv2.remap(band.detail, x, y, cv2.INTER_LINEAR)[active][select]
                use = amount > 0
                select, amount = select[use], amount[use]
                fine = cv2.remap(band.fine, x, y, cv2.INTER_LINEAR)[active][select]
                native = sample_rgb(camera.photo, xy[detail][use])
                delta[select] += (native - previous[select] - fine) * amount[:, None]
                provenance[top + yy[select], xx[select]] = np.where(amount >= .999, i + 1, i + 4)
                detail_counts[i] += len(select)
        output = np.rint(previous + delta).clip(0, 255).astype(np.uint8)
        result[rows][active] = output
        changed += int(np.any(output != previous, axis=1).sum())
    return result, provenance, detail_counts, changed


def harmonize_face(atlas, source, vertices, faces, uv, uv_faces, normals, cameras, face_masks, raster):
    """Level the photographed face overlap before the atlas is extended into unseen areas."""
    face_masks = [cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0 for mask in face_masks]
    photographed = source >= 0
    crown = np.zeros(len(faces), dtype=bool)
    owner, bands, selection = control_plan(atlas, vertices, faces, uv, uv_faces, crown, normals, cameras, None,
                                           face_masks=face_masks, photographed=photographed)
    if not bands:
        return atlas, selection
    result, provenance, counts, changed = render_native(
        atlas, vertices, faces, uv, uv_faces, crown, normals, cameras, owner, bands,
        raster=raster, face_masks=face_masks, photographed=photographed,
    )
    full_detail = (provenance > 0) & (provenance <= len(cameras))
    source[full_detail] = provenance[full_detail].astype(np.int8) - 1
    return result, {"applied": bool(changed), "changed_texels": changed, "control_wh": list(owner.shape[::-1]),
                    "detail_texels": dict(zip(VIEWS, counts.tolist())), "graphcut": selection}


def bake(base, inference, images, masks, frontal_profile, output):
    metadata = json.loads((base / "texture_report.json").read_text())
    calibration = json.loads((base / "camera.json").read_text())["views"]
    profile = json.loads(frontal_profile.read_text())["views"]["F"]
    with Image.open(base / "head.png") as original:
        atlas = np.asarray(original.convert("RGB"))
    wh = np.array(atlas.shape[1::-1])
    if metadata["atlas_wh"] != wh.tolist() or profile["image_sha256"] != metadata["views"]["F"]["photo_sha256"]:
        raise ValueError("Atlas or frontal feature observations do not match the baseline")
    vertices, faces, uv, uv_faces = read_mesh(base / "mesh.npz")
    with np.load(base / "mesh.npz", allow_pickle=False) as mesh:
        crown = mesh["crown_face_mask"]
    if uv is None or crown.shape != (len(faces),) or crown.dtype != bool:
        raise ValueError("Expected the native UV chart and its inferred crown labels")
    margin = metadata["gutter_texels"] / wh
    uv = uv * (1 - 2 * margin) + margin
    normals = primary_normals(vertices, faces)
    polygons = read_mask(masks)
    cameras = []
    for view in VIEWS:
        camera, record = load_camera(view, inference, images, polygons, vertices, faces)
        if (record["photo_sha256"] != metadata["views"][view]["photo_sha256"]
                or not np.allclose(camera.world_to_camera, calibration[view]["world_to_camera"])
                or not np.allclose(camera.intrinsics, calibration[view]["intrinsics"])):
            raise ValueError(f"{view}: source photo or camera differs from the baseline")
        cameras.append(camera)
    owner, bands, selection = control_plan(atlas, vertices, faces, uv, uv_faces, crown, normals, cameras, profile)
    result, provenance, counts, changed = render_native(
        atlas, vertices, faces, uv, uv_faces, crown, normals, cameras, owner, bands
    )
    if not changed or not counts.all():
        raise ValueError("Expected a photographed overlap contribution from all three cameras")
    with TemporaryDirectory(prefix=".photo-bake-", dir=output.parent) as tmp:
        scene = Path(tmp) / "scene"
        scene.mkdir()
        for name in ("head.obj", "head.mtl", "mesh.npz", "camera.json"):
            shutil.copyfile(base / name, scene / name)
        Image.fromarray(result).save(scene / "head.png", compress_level=3)
        Image.fromarray(provenance).save(scene / "detail_source.png", compress_level=3)
        Image.fromarray((owner + 1).astype(np.uint8)).save(scene / "owner_control.png")
        write_package(scene)
        report = {"atlas_wh": wh.tolist(), "detail_texels": dict(zip(VIEWS, counts.tolist())),
                  "changed_texels": changed, "control_wh": list(owner.shape[1::-1]), "graphcut": selection,
                  "source_sha256": {v: metadata["views"][v]["photo_sha256"] for v in VIEWS},
                  "detail_source_png": "0: baseline detail; 1/2/3: F/L/R; 4/5/6: tapered F/L/R",
                  "owner_control_png": "Planned UV owner: 0 none; 1/2/3 F/L/R"}
        (scene / "fusion_report.json").write_text(json.dumps(report, indent=2) + "\n")
        scene.rename(output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "inference", "images", "masks", "frontal-profile", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new directory inside an existing parent")
    cv2.setNumThreads(3)
    bake(args.base, args.inference, args.images, args.masks, args.frontal_profile, args.output)
