"""Aligned source photographs, visible regions and color errors for the optional lighting audit."""

from dataclasses import dataclass
import json

import cv2
import numpy as np
from PIL import Image

from audit_head_fusion import filtered_render, mip_chain, save_panels, screen_surface
from file_hash import digest
from texture_head_case9 import VIEWS, project, read_mask, read_mesh, smoothstep


def frame_pixels(native, record):
    a = np.asarray(record["frame_from_native"])
    return np.asarray(native) @ a[:2, :2].T + a[:2, 2]


def outline_pixels(polygon, size, record):
    native = (polygon + .5) * np.asarray(record["native_size_wh"]) / size - .5
    return frame_pixels(native, record)


def pixel_mask(shape, outline):
    return cv2.fillPoly(np.zeros(shape, np.uint8), [np.rint(outline * 16).astype(np.int32)], 1, shift=4)


@dataclass
class Capture:
    record: dict
    photo: np.ndarray
    original_render: np.ndarray
    uv_xy: np.ndarray
    depth: np.ndarray
    head_distance: np.ndarray
    sampled_surface: np.ndarray
    reserved: np.ndarray
    regions: dict
    native_crop: tuple


def original_scene(base):
    meta = json.loads((base/"texture_report.json").read_text())
    with Image.open(base/"head.png") as original:
        atlas = np.array(original.convert("RGB"))
    wh = np.array(atlas.shape[1::-1])
    if not np.array_equal(wh, meta["atlas_wh"]):
        raise ValueError("V5 and the native UV layout differ")
    vertices, faces, uv, uv_faces = read_mesh(base/"mesh.npz")
    margin = meta["gutter_texels"]/wh
    with np.load(base/"mesh.npz", allow_pickle=False) as data:
        crown = data["crown_face_mask"]
    return atlas, (vertices, faces, uv*(1-2*margin)+margin, uv_faces), crown


def capture_inputs(base, data, atlas, mesh, crown):
    rigs = json.loads((base/"camera.json").read_text())["views"]
    hashes = json.loads((base/"fusion_report.json").read_text())["source_sha256"]
    labels = json.loads((data/"observations.json").read_text())["views"]
    guides = json.loads((data/"traces.json").read_text())
    size, polygons = read_mask(data/"head_rois.json")
    levels, wh = mip_chain(atlas), np.array(atlas.shape[1::-1])
    captures = {}
    for i, v in enumerate(VIEWS):
        rec = rigs[v]
        w, h = rec["frame_size_wh"]
        path = data/"photos"/f"{v}_img_cross.jpg"
        if not (digest(path) == hashes[v] == labels[v]["image_sha256"] == guides["photos_sha256"][v]):
            raise ValueError(f"{v}: original photo and review must have the V5 fingerprint")
        with Image.open(path) as original:
            nw, nh = original.size
            expected = [[w/nw, 0, (w/nw-1)/2], [0, h/nh, (h/nh-1)/2], [0, 0, 1]]
            np.testing.assert_allclose(rec["frame_from_native"], expected, atol=1e-8, rtol=0)
            photo = np.array(original.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        ids, xy, _, depth = screen_surface(*mesh, wh, rec, (w, h))
        visible = ids >= 0
        image = filtered_render(levels, xy, visible)
        head = pixel_mask((h, w), outline_pixels(polygons[v], size, rec)).astype(bool)
        distance = cv2.distanceTransform(head.astype(np.uint8), cv2.DIST_L2, 5)
        landmarks = np.array(labels[v]["landmarks68"])
        hull = cv2.convexHull(frame_pixels(landmarks, rec).astype(np.float32))[:, 0]
        face = cv2.erode(pixel_mask((h, w), hull), np.ones((7, 7), np.uint8)).astype(bool)
        y, x = np.indices((h, w))
        reserved = ((x//24 + 3*(y//24) + i) % 4) == 0
        near = "eye_B" if v == "L" else "eye_A"
        regions = {"head": visible & head, "face": visible & head & face}
        regions["face_reserved"] = regions["face"] & reserved
        for key in ("lip", "nose", near):
            x0, y0, x1, y1 = guides["views"][v]["boxes"][key]
            regions[key] = regions["face"] & (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        jaw, wing = (14, 35) if v == "L" else (2, 31)
        center = np.rint(.48*landmarks[jaw]+.52*landmarks[wing]).astype(int)
        crop = (*map(int, center-256), 512, 512)
        captures[v] = Capture(rec, photo, image, xy, depth, distance, visible & ~crown[ids.clip(min=0)],
                              reserved, regions, crop)
    return captures


def support(points, normals, capture):
    rec = capture.record
    pose = np.asarray(rec["world_to_camera"])
    xy, z = project(points, np.asarray(rec["intrinsics"]), pose)
    ray = -pose[:3, 3] @ pose[:3, :3] - points
    cosine = np.einsum("ni,ni->n", normals, ray)/np.maximum(np.linalg.norm(ray, axis=1), 1e-8)
    h, w = capture.depth.shape
    ix, iy = np.rint(np.clip(xy, [0, 0], [w-1, h-1])).astype(np.int32).T
    known = capture.depth[iy, ix]
    clearance = capture.head_distance[iy, ix]
    visible = ((xy >= 0) & (xy <= [w-1, h-1])).all(axis=1) & np.isfinite(known) & (z > 0)
    weight = (visible * (1-smoothstep(np.abs(known-z), .0015*z, .006*z))
              * smoothstep(cosine, .08, .68) * smoothstep(clearance, 3, 12))
    return xy, weight.astype(np.float32)


def scores(photo, image, mask):
    if not mask.any():
        raise ValueError("No same-view photo observations for this region")
    a, b = [v[mask].astype(np.float32) for v in (photo, image)]
    def lab(values):
        return cv2.cvtColor((values/255)[:, None], cv2.COLOR_RGB2LAB)[:, 0]
    error = b-a
    return {"pixels": int(mask.sum()), "rgb_mae": float(abs(error).mean()),
            "delta_E76": float(np.linalg.norm(lab(a)-lab(b), axis=1).mean()),
            "mean_rgb_shift_render_minus_photo": error.mean(axis=0).tolist()}


def comparisons(scene, photos, mesh, wh, captures, original_levels, levels_for):
    name = "angle"
    stats, full_panels, detail_panels = {}, [], []
    for view, c in captures.items():
        corrected_levels = levels_for(view)
        rendered = filtered_render(corrected_levels, c.uv_xy, np.isfinite(c.depth))
        stats[view] = {area: {k: scores(c.photo, im, mask) for k, im in (("V5", c.original_render), (name, rendered))}
                       for area, mask in c.regions.items()}
        xx, yy, ww, hh = cv2.boundingRect((c.head_distance > 0).astype(np.uint8))
        crop = np.s_[max(0, yy-8):yy+hh+8, max(0, xx-8):xx+ww+8]
        images = [im[crop] for im in (c.photo, c.original_render, rendered)]
        full_panels.append((view, images))
        for label, image in zip(("photo", "V5", name), images):
            Image.fromarray(image).save(scene/f"{view}_{label}.png")
        x, y, w, h = c.native_crop
        k = np.linalg.solve(c.record["frame_from_native"], c.record["intrinsics"])
        k[:2, 2] -= [x, y]
        local = {**c.record, "intrinsics": k}
        ids, tex, _, _ = screen_surface(*mesh, wh, local, (w, h))
        visible = ids >= 0
        with Image.open(photos/f"{view}_img_cross.jpg") as source:
            native = np.array(source.crop((x, y, x+w, y+h)).convert("RGB"))
        detail = [native, *(filtered_render(levels, tex, visible) for levels in (original_levels, corrected_levels))]
        detail_panels.append((view+" native cheek", detail))
        stats[view]["native_cheek"] = {k: scores(native, im, visible) for k, im in zip(("V5", name), detail[1:])}
        stats[view]["native_crop_xywh"] = c.native_crop
        for label, image in zip(("photo", "V5", name), detail):
            Image.fromarray(image).save(scene/f"{view}_native_{label}.png")
    captions = ("Original JPEG", "V5 static texture", "Own capture / baked UV")
    save_panels(full_panels, scene/"angle_photo_comparison.jpg", captions)
    save_panels(detail_panels, scene/"angle_native_cheeks.jpg", captions)
    return stats
