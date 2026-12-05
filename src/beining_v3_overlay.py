"""Apply the SDK190 V3 display correction to a finished continuous UV atlas."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
from PIL import Image

from beining_inputs import write_json
from head_texture_seams import boundary_jump
from texture_head_case9 import (VIEWS, control_observations, load_camera, primary_normals,
                                project, rasterize, read_mask, read_mesh, sample_rgb, write_package)


SDK190_REVISION = "aee1529439f5d5071a765f6538d07b88da640db9"
SDK_CAMERA_ORDER = (1, 0, 2)  # SDK L/F/R, continuous UV F/L/R
CONTROL_LONG_EDGE = 1536
RAW_DELTA_LIMIT = 48
STRIPE_ROWS = 64


def stripes(height):
    return (slice(top, min(top + STRIPE_ROWS, height)) for top in range(0, height, STRIPE_ROWS))


def selected_photo_colors(baseline, sources, mesh, cameras):
    vertices, faces, uv, uv_faces = mesh
    height, width = sources.shape
    xy = ((uv * [1, -1] + [0, 1]) * [width, height] - .5).astype(np.float32)
    ids, a, b, unused, overlap = rasterize(xy, uv_faces, width, height, np.empty(0, np.float32))
    del unused
    if overlap or np.any((ids < 0) & (sources >= 0)):
        raise ValueError("V3 photo sources do not match the rasterized UV chart")
    raw = baseline.copy()
    for rows in stripes(height):
        y, x = np.nonzero(sources[rows] >= 0)
        row = y + rows.start
        weight_a = a[row, x]
        weight_b = b[row, x]
        barycentric = np.column_stack((weight_a, weight_b, 1 - weight_a - weight_b))
        points = np.einsum("ij,ijk->ik", barycentric, vertices[faces[ids[row, x]]])
        labels = sources[row, x]
        for index, camera in enumerate(cameras):
            chosen = labels == index
            if chosen.any():
                frame, _ = project(points[chosen], camera.intrinsics, camera.world_to_camera)
                affine = camera.frame_to_native
                samples = sample_rgb(camera.photo, frame @ affine[:2, :2].T + affine[:2, 2])
                raw[row[chosen], x[chosen]] = np.rint(samples).clip(0, 255).astype(np.uint8)
    return raw


def prepare_native_colors(baseline, raw, sources):
    # A finished texel may already be outside the SDK's allowed offset from its photo.
    # Preserve it as-is so the additional pass cannot abruptly clamp that color.
    labels = np.array([-1, -1, 1, 0, 2], np.int16)[sources + 2]
    protected_count = 0
    for rows in stripes(len(labels)):
        raw_delta = np.abs(raw[rows].astype(np.int16) - baseline[rows]).max(axis=2)
        protected = (labels[rows] >= 0) & (raw_delta > RAW_DELTA_LIMIT)
        labels[rows][protected] = -1
        raw[rows][protected] = baseline[rows][protected]
        protected_count += int(protected.sum())
    return labels, protected_count


def write_control(path, observations, scores, baseline, raw, labels):
    height, width = labels.shape
    small_h, small_w = scores.shape[:2]
    size = (small_w, small_h)
    owners = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    nearest_raw = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST)
    support = cv2.resize((labels >= 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    correction = np.empty((small_h, small_w, 3), np.float32)
    for channel in range(3):
        rgb_index = 2 - channel
        delta = baseline[..., rgb_index].astype(np.float32) - raw[..., rgb_index]
        average = cv2.resize(delta, size, interpolation=cv2.INTER_AREA)
        correction[..., channel] = np.clip(average / np.maximum(support, 1e-6), -RAW_DELTA_LIMIT, RAW_DELTA_LIMIT)
    rescued_count = 0
    with path.open("wb") as stream:
        np.array([small_w, small_h, width, height], np.int32).tofile(stream)
        for sdk_index, photo_index in enumerate(SDK_CAMERA_ORDER):
            visible = scores[..., photo_index] > 0
            rescued = (owners == sdk_index) & ~visible
            colors = np.rint(observations[photo_index]).clip(0, 255).astype(np.uint8)
            colors[rescued] = nearest_raw[rescued]
            bgra = cv2.cvtColor(colors, cv2.COLOR_RGB2BGRA)
            bgra[..., 3] = np.where(visible | rescued, 255, 0)
            bgra.tofile(stream)
            rescued_count += int(rescued.sum())
        owners.tofile(stream)
        correction.tofile(stream)
    return rescued_count


def write_native(path, baseline, raw, labels):
    with path.open("wb") as stream:
        for rows in stripes(len(labels)):
            alpha = np.where(labels[rows] >= 0, 255, 0)
            for rgb in (raw[rows], baseline[rows]):
                bgra = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGRA)
                bgra[..., 3] = alpha
                bgra.tofile(stream)
            labels[rows].tofile(stream)


def read_native(path, baseline, labels):
    height, width = labels.shape
    corrected = np.empty_like(baseline)
    with path.open("rb") as stream:
        for rows in stripes(height):
            count = rows.stop - rows.start
            block = np.fromfile(stream, dtype=np.uint8, count=count * width * 4).reshape(count, width, 4)
            valid = labels[rows] >= 0
            rgb = block[..., :3][..., ::-1]
            if not np.array_equal(block[..., 3] > 0, valid) or not np.array_equal(rgb[~valid], baseline[rows][~valid]):
                raise ValueError("V3 changed texels outside its photographic support")
            corrected[rows] = rgb
        if stream.read(1):
            raise ValueError("Unexpected data after the V3 atlas")
    return corrected


def overlay_colors(baseline, sources, mesh, cameras, depth_tolerances, helper, work):
    vertices, faces, uv, uv_faces = mesh
    height, width = sources.shape
    if sources.shape != baseline.shape[:2] or min(width, height) < 8 or max(width, height) >= 32767:
        raise ValueError("Invalid continuous atlas dimensions for SDK190 V3")
    raw = selected_photo_colors(baseline, sources, mesh, cameras)
    labels, protected_count = prepare_native_colors(baseline, raw, sources)
    scale = min(1., CONTROL_LONG_EDGE / max(width, height))
    size = (max(8, round(width * scale)), max(8, round(height * scale)))
    observations, scores = control_observations(size, uv, uv_faces, vertices, faces,
                                                primary_normals(vertices, faces), cameras, *depth_tolerances)
    control, native, corrected_file, report_file = (work / name for name in
                                                    ("control.bin", "native.bin", "corrected.bin", "report.json"))
    rescued_count = write_control(control, observations, scores, baseline, raw, labels)
    write_native(native, baseline, raw, labels)
    del raw, observations, scores
    start = monotonic()
    subprocess.run([helper, control, native, corrected_file, report_file], check=True)
    elapsed = monotonic() - start
    corrected = read_native(corrected_file, baseline, labels)
    active = labels >= 0
    before, count = boundary_jump(baseline, sources, active)
    after, _ = boundary_jump(corrected, sources, active)
    report = {
        "implementation": "SDK190 native C++ V3 on the final continuous UV texture",
        "revision": SDK190_REVISION,
        "owner_control_centers_from_native": rescued_count,
        "outside_sdk_raw_delta_bound_protected_texels": protected_count,
        "controlled_native_texels": int(active.sum()),
        "native_changed_texels": int(np.count_nonzero(np.any(corrected != baseline, axis=2))),
        "solver_and_native_application_s": elapsed,
        "fixed_native_owner_edges": count,
        "fixed_owner_edge_mean_rgb_before_after": [float(before.mean()), float(after.mean())] if count else None,
        "native_report": json.loads(report_file.read_text(encoding="utf-8")),
    }
    return corrected, report


def apply_v3_overlay(args, out, sources, helper):
    vertices, faces, uv, uv_faces = read_mesh(args.mesh)
    mesh = (vertices.astype(np.float32), faces, uv, uv_faces)
    polygons = read_mask(args.masks)
    cameras = [load_camera(view, args.inference, args.images, polygons, mesh[0], faces,
                           mask_extension=args.mask_extensions.get(view))[0] for view in VIEWS]
    texture_path = out / "face_texture.png"
    with Image.open(texture_path) as image:
        baseline = np.asarray(image.convert("RGB"))
    print("Applying the SDK190 V3 overlay to the final atlas", flush=True)
    with TemporaryDirectory(prefix=".sdk190-v3-", dir=out) as temporary:
        corrected, report = overlay_colors(baseline, sources, mesh, cameras,
                                          (args.strict_depth, args.relaxed_depth), helper, Path(temporary))
    if report["native_changed_texels"]:
        Image.fromarray(corrected).save(texture_path, compress_level=3)
        write_package(out, name="face", texture_name="face_texture.png")
    report_path = out / "texture_report.json"
    texture_report = json.loads(report_path.read_text(encoding="utf-8"))
    texture_report["sdk190_v3_overlay"] = report
    write_json(report_path, texture_report)
