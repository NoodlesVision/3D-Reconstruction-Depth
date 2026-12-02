"""Keep the native frontal photograph coherent on visible facial features."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from texture_head_case9 import load_camera, primary_normals, project, rasterize, read_mask, read_mesh
from texture_head_case9 import sample_camera, sample_rgb, smoothstep, write_package


# Case 9 feature boxes in the 600 x 900 reference of the original F photo.
FRONT_REVIEW = {
    "brows": [(144, 374, 266, 418), (357, 379, 484, 424)],
    "eyelids_and_lashes": [(154, 453, 268, 506), (350, 449, 477, 502)],
    "nose": [(231, 552, 379, 627)],
    "lips": [(229, 668, 390, 738)],
    "forehead_hair": [(270, 202, 500, 377)],
    "cheeks": [(133, 520, 217, 642), (398, 518, 483, 642)],
}


def feature_flags(camera, profile):
    """Build feathered frontal support in the estimated camera raster."""
    ph, pw = camera.photo.shape[:2]
    size = np.asarray([pw, ph])
    if profile["image_size"] != size.tolist():
        raise ValueError("The face outline must use the frontal original pixel frame")
    matte = np.zeros(camera.depth.shape, dtype=np.uint8)
    detail = np.zeros_like(matte, dtype=np.float32)
    tone = np.zeros_like(detail)
    y, x = np.indices(matte.shape, dtype=np.float32)
    native_to_frame = np.linalg.inv(camera.frame_to_native)
    outline = np.asarray(profile["face_polygon"], dtype=np.float64)
    outline = outline @ native_to_frame[:2, :2].T + native_to_frame[:2, 2]
    cv2.fillPoly(matte, [np.rint(outline * 16).astype(np.int32)], 1, shift=4)
    for region, tone_strength in (("brows", .28), ("eyelids_and_lashes", .20), ("nose", .62), ("lips", .53)):
        for x0, y0, x1, y1 in profile.get("feature_boxes", FRONT_REVIEW)[region]:
            # The rounded weights put the handoff away from feature edges
            # without leaving a rectangular exposure patch in surrounding skin.
            corners = (np.array([[x0 - 17, y0 - 16], [x1 + 17, y1 + 16]]) + .5) * size / [600, 900] - .5
            mapped = corners @ native_to_frame[:2, :2].T + native_to_frame[:2, 2]
            cx, cy = mapped.mean(axis=0)
            rx, ry = np.ptp(mapped, axis=0) / 2
            radius = np.hypot((x - cx) / rx, (y - cy) / ry)
            detail = np.maximum(detail, 1 - smoothstep(radius, .62, 1.10))
            tone = np.maximum(tone, tone_strength * (1 - smoothstep(radius, .50, 1.12)))
    strand_band = np.asarray(profile.get("strand_band", [[249, 205], [280, 185], [359, 208], [454, 267], [500, 322],
                                                         [503, 378], [460, 359], [404, 322], [329, 266], [268, 233]]))
    if strand_band.size:
        strand_native = (strand_band + .5) * size / [600, 900] - .5
        mapped = strand_native @ native_to_frame[:2, :2].T + native_to_frame[:2, 2]
        hair = np.zeros_like(matte)
        cv2.fillPoly(hair, [np.rint(mapped * 16).astype(np.int32)], 1, shift=4)
        hair_strength = cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 6)
        detail = np.maximum(detail, smoothstep(hair_strength, .14, .87))
        tone = np.maximum(tone, .26 * hair_strength)
    distance = (
        cv2.distanceTransform(matte, cv2.DIST_L2, 5)
        - cv2.distanceTransform(1 - matte, cv2.DIST_L2, 5)
    )
    return distance, detail, tone


def remap_field(field, xy):
    """Sample a camera field in bounded batches for OpenCV's remap limits."""
    return np.concatenate([
        cv2.remap(field, x[None], y[None], cv2.INTER_LINEAR)[0]
        for x, y in (xy[start:start + 16000].astype(np.float32).T for start in range(0, len(xy), 16000))
    ])


def original_detail(photo, xy):
    return np.concatenate([
        cv2.remap(photo, x[None], y[None], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[0]
        for x, y in (xy[start:start + 16000].astype(np.float32).T for start in range(0, len(xy), 16000))
    ]).astype(np.float32)


def front_samples(camera, distance, feature_detail, feature_tone, points, normals):
    frame_xy, z = project(points, camera.intrinsics, camera.world_to_camera)
    h, w = camera.depth.shape
    x, y = frame_xy.T
    valid = (z > 0) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    ix = np.rint(np.clip(x, 0, w - 1)).astype(np.int32)
    iy = np.rint(np.clip(y, 0, h - 1)).astype(np.int32)
    depth = camera.depth[iy, ix]
    relative = np.abs(z - depth) / np.maximum(depth, 1e-4)
    own_mesh_z = camera.mesh_depth[iy, ix]
    valid &= np.isfinite(own_mesh_z) & (z <= own_mesh_z + np.maximum(.001, z * .006))
    valid &= (depth > 0) & (z <= depth * 1.055)
    center = -camera.world_to_camera[:3, 3] @ camera.world_to_camera[:3, :3]
    ray = center - points
    facing = (normals * ray).sum(axis=1) / np.maximum(np.linalg.norm(ray, axis=1), 1e-8)
    region = smoothstep(remap_field(distance, frame_xy), -9, 28)
    core = remap_field(feature_detail, frame_xy)
    head = smoothstep(camera.mask_distance[iy, ix], 8, 24)
    angle = smoothstep(facing, .32, .71)
    angle = np.maximum(angle, core * smoothstep(facing, .19, .44))
    evidence = 1 - smoothstep(relative, .037, .070)
    support = valid * head * angle * evidence
    details = support * np.maximum(core, .06 * region)
    tone = support * np.maximum(remap_field(feature_tone, frame_xy), .025 * region)
    xy = frame_xy @ camera.frame_to_native[:2, :2].T + camera.frame_to_native[:2, 2]
    return details.astype(np.float32), tone.astype(np.float32), xy


def source_tests(camera, sides, points, normals, base_tone, shift):
    """Find likely side-source intrusions and bound incompatible color changes."""
    protected = np.zeros(len(points), dtype=np.float32)
    side_score = np.zeros_like(protected)
    _, front_score, _ = sample_camera(camera, points, normals, True, .040, .105)
    for side_camera in sides:
        xy, score, _ = sample_camera(side_camera, points, normals, False, .040, .105)
        side_score = np.maximum(side_score, score)
        strong = score >= .065
        if not strong.any():
            continue
        side = sample_rgb(side_camera.low_photo, xy[strong])
        before = np.mean(np.abs(base_tone[strong] - side), axis=1)
        after = np.mean(np.abs(base_tone[strong] + shift[strong] - side), axis=1)
        quality = smoothstep(score[strong], .065, .30)
        conflict = smoothstep(after - before, .7, 5)
        protected[strong] = np.maximum(protected[strong], quality * conflict)
    disputed = smoothstep(side_score / np.maximum(front_score, .025), .72, 1.12)
    return protected, disputed


def bake_front_layer(base, camera, sides, fields, vertices, faces, uv, uv_faces, crown_mask):
    h, w = base.shape[:2]
    target_xy = np.column_stack((uv[:, 0] * w - .5, (1 - uv[:, 1]) * h - .5)).astype(np.float32)
    ids, a, b, depth, overlap = rasterize(target_xy, uv_faces, w, h, np.empty(0, np.float32))
    del depth
    if overlap:
        raise ValueError(f"The input atlas contains overlapping UV interiors ({overlap})")
    normals = primary_normals(vertices, faces)
    result = base.copy()
    base_tone = cv2.blur(base, (49, 49), borderType=cv2.BORDER_REFLECT_101)
    weight_map = np.zeros((h, w), dtype=np.uint8)
    changed = 0
    for top in range(0, h, 96):
        block = np.s_[top:min(h, top + 96)]
        local = ids[block]
        area = (local >= 0) & ~crown_mask[np.maximum(local, 0)]
        if not area.any():
            continue
        corners = faces[local[area]]
        bary = np.column_stack((a[block][area], b[block][area], 1 - a[block][area] - b[block][area]))
        vertices_at_texel = np.einsum("ni,nij->nj", bary, vertices[corners])
        angle_at_texel = np.einsum("ni,nij->nj", bary, normals[corners])
        angle_at_texel /= np.maximum(np.linalg.norm(angle_at_texel, axis=1, keepdims=True), 1e-8)
        detail, tone, positions = front_samples(camera, *fields, vertices_at_texel, angle_at_texel)
        byte_weight = np.rint(detail * 255).astype(np.uint8)
        owner = byte_weight > 0
        iy, ix = np.nonzero(area)
        iy, ix = iy[owner], ix[owner]
        if not len(iy):
            continue
        old_rgb = base[block][iy, ix]
        old_low = base_tone[block][iy, ix].astype(np.float32)
        original_rgb = original_detail(camera.photo, positions[owner])
        new_low = sample_rgb(camera.low_photo, positions[owner])
        detail_delta = (original_rgb - new_low) - (old_rgb - old_low)
        tone_delta = tone[owner, None] * (new_low - old_low)
        protect, disputed = source_tests(
            camera, sides, vertices_at_texel[owner], angle_at_texel[owner], old_low, tone_delta,
        )
        detail_alpha = detail[owner] * (.12 + .88 * disputed) * (1 - .37 * protect)
        tone_delta *= (.05 + 1.45 * disputed * (1 - .65 * protect))[:, None]
        # Preserve mixed skin tone where the geometric projection disagrees.
        # The native F high frequencies still replace conflicting side detail.
        rgb = old_rgb + detail_alpha[:, None] * detail_delta + np.clip(tone_delta, -14, 14)
        rgb = np.rint(rgb).clip(0, 255).astype(np.uint8)
        changed += int(np.count_nonzero(np.any(rgb != old_rgb, axis=1)))
        result[block][iy, ix] = rgb
        weight_map[block][iy, ix] = np.rint(detail_alpha * 255).astype(np.uint8)
    return result, weight_map, changed


def screen_colors(atlas, camera, uv, uv_faces):
    renderable = (camera.mesh_faces >= 0) & (camera.mask_distance > 0)
    triangles = uv_faces[camera.mesh_faces[renderable]]
    a, b = camera.mesh_a[renderable], camera.mesh_b[renderable]
    uv_at_pixel = np.einsum("ij,ijk->ik", np.column_stack((a, b, 1 - a - b)), uv[triangles])
    h, w = atlas.shape[:2]
    positions = np.column_stack((uv_at_pixel[:, 0] * w - .5, (1 - uv_at_pixel[:, 1]) * h - .5))
    canvas = np.zeros((*renderable.shape, 3), dtype=np.uint8)
    canvas[renderable] = np.rint(sample_rgb(atlas, positions)).clip(0, 255).astype(np.uint8)
    return canvas, renderable


def screen_audit(base, after, camera, uv, uv_faces, view, feature_boxes=FRONT_REVIEW):
    old, renderable = screen_colors(base, camera, uv, uv_faces)
    new, _ = screen_colors(after, camera, uv, uv_faces)
    h, w = renderable.shape
    n_y, n_x = np.indices((h, w), dtype=np.float32)
    xy = np.column_stack((n_x.ravel(), n_y.ravel()))
    xy = xy @ camera.frame_to_native[:2, :2].T + camera.frame_to_native[:2, 2]
    photo = np.rint(sample_rgb(camera.photo, xy)).clip(0, 255).astype(np.uint8).reshape(h, w, 3)
    old_error = np.abs(old.astype(np.int16) - photo).mean(axis=2)
    new_error = np.abs(new.astype(np.int16) - photo).mean(axis=2)
    regions = {"photographed_head": renderable}
    if view == "F":
        native_h, native_w = camera.photo.shape[:2]
        reference = (xy + .5) * np.array([600 / native_w, 900 / native_h]) - .5
        x, y = reference.T.reshape(2, h, w)
        for name, boxes in feature_boxes.items():
            zone = np.zeros((h, w), dtype=bool)
            for x0, y0, x1, y1 in boxes:
                zone |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            regions[name] = renderable & zone
    return {
        name: {
            "pixels": int(zone.sum()),
            "rgb_mean_absolute_error_before": float(old_error[zone].mean()),
            "rgb_mean_absolute_error_after": float(new_error[zone].mean()),
            "rgb_error_p90_before": float(np.quantile(old_error[zone], .9)),
            "rgb_error_p90_after": float(np.quantile(new_error[zone], .9)),
        }
        for name, zone in regions.items() if zone.any()
    }


def build(base_dir, observations, photo_dir, inference, masks, output):
    with np.load(base_dir / "mesh.npz", allow_pickle=False) as source:
        crown = source["crown_face_mask"]
    vertices, faces, uv, uv_faces = read_mesh(base_dir / "mesh.npz")
    if crown.shape != (len(faces),) or crown.dtype != bool:
        raise ValueError("The model must identify its inferred crown triangles")
    metadata = json.loads((base_dir / "texture_report.json").read_text(encoding="utf-8"))
    with Image.open(base_dir / "head.png") as image:
        atlas = np.asarray(image.convert("RGB"))
    h, w = atlas.shape[:2]
    if [w, h] != metadata["atlas_wh"]:
        raise ValueError("The actual atlas does not match its recorded layout")
    margin = metadata["gutter_texels"] / np.asarray([w, h], dtype=np.float64)
    uv = np.clip(uv, 0, 1) * (1 - 2 * margin) + margin
    frontal = json.loads(observations.read_text(encoding="utf-8"))["views"]["F"]
    digest = hashlib.sha256((photo_dir / "F_img_cross.jpg").read_bytes()).hexdigest()
    if digest != frontal["image_sha256"]:
        raise ValueError("The front outline was marked on a different photo")
    polygon = read_mask(masks)
    cameras = {
        view: load_camera(view, inference, photo_dir, polygon, vertices, faces, native_lowpass=True)[0]
        for view in ("F", "L", "R")
    }
    camera = cameras["F"]
    fields = feature_flags(camera, frontal)
    final, weights, changed = bake_front_layer(
        atlas, camera, (cameras["L"], cameras["R"]), fields, vertices, faces, uv, uv_faces, crown,
    )
    measures = {view: screen_audit(atlas, final, item, uv, uv_faces, view, frontal.get("feature_boxes", FRONT_REVIEW))
                for view, item in cameras.items()}
    output.mkdir(parents=True, exist_ok=False)
    for name in ("head.obj", "head.mtl"):
        shutil.copyfile(base_dir / name, output / name)
    Image.fromarray(final).save(output / "head.png", compress_level=3)
    # The weight preview is for inspection. The baked atlas stays native.
    display = Image.fromarray(weights)
    display.thumbnail((1200, 1200), Image.Resampling.BOX)
    display.save(output / "front_anchoring.png")
    write_package(output)
    record = {
        "method": "Bicubic frontal detail on disputed photo sources with bounded tone and side protection",
        "atlas_wh": [w, h],
        "base_texture_sha256": hashlib.sha256((base_dir / "head.png").read_bytes()).hexdigest(),
        "frontal_photo_sha256": digest,
        "changed_texels": changed,
        "front_weight_positive_texels": int(np.count_nonzero(weights)),
        "full_detail_weight_texels": int(np.count_nonzero(weights == 255)),
        "screen_measurement": "Same mesh projected at the estimated image intrinsics and pose for each photograph",
        "regions": measures,
    }
    (output / "front_texture_report.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    cv2.setNumThreads(3)
    build(arguments.base, arguments.observations, arguments.photos, arguments.inference, arguments.masks, arguments.output)
