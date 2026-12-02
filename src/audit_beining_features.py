"""Compare delivered eye and nose crops against the same source pixels before and after a rebuild."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from audit_head_fusion import compare, filtered_render, mip_chain, save_panels, screen_surface
from beining_inputs import VIEWS, write_json
from file_hash import digest
from texture_head_case9 import project, rasterize, read_mesh


def render_views(model, extras):
    vertices, faces, uv, uv_faces = read_mesh(model/"mesh.npz")
    texture = json.loads((model/"texture_report.json").read_text())
    wh = np.array(texture["atlas_wh"])
    inset = texture["gutter_texels"]/wh
    with Image.open(model/"head.png") as original:
        chain = mip_chain(np.asarray(original.convert("RGB")))
    result = {}
    cameras = json.loads((model/"camera.json").read_text())["views"]
    crown = json.loads((model/"geometry_report.json").read_text())["crown_repair"]["status"]
    with np.load(model/"mesh.npz", allow_pickle=False) as archive:
        cap = archive["crown_face_mask"]
        opened = crown in ("open_trim", "original_edge")
    for v, c in {**cameras, **extras}.items():
        ids, xy, _, _ = screen_surface(vertices, faces, uv*(1-2*inset)+inset, uv_faces, wh, c, c["frame_size_wh"], front_only=opened)
        visible = ids >= 0
        charts = np.where(visible, cap[np.maximum(ids, 0)], -1) if cap.any() or opened else None
        result[v] = filtered_render(chain, xy, visible, charts=charts), visible
    return result


def orbit_views(before):
    vertices = read_mesh(before/"mesh.npz")[0]
    c = json.loads((before/"camera.json").read_text())["views"]["F"]
    front = np.array(c["world_to_camera"])
    xyz = vertices @ front[:3, :3].T+front[:3, 3]
    span = np.ptp(xyz[:, 1])
    target = np.median(xyz, axis=0)
    target[2] += .11*span
    cameras = {}
    for name, yaw, pitch in (("Oblique", -36, 4), ("Crown", -6, 67)):
        yaw, pitch = np.deg2rad([yaw, pitch])
        axis = np.array([-np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
        right = np.cross([0, 1, 0], axis)
        right /= np.linalg.norm(right)
        rot = np.array([right, np.cross(axis, right), axis])
        view = np.eye(4)
        view[:3, :3] = rot
        view[:3, 3] = -rot@(target-2.2*span*axis)
        cameras[name] = {"world_to_camera": (view@front).tolist(), "frame_size_wh": [820, 880],
                         "intrinsics": [[1510, 0, 410.], [0, 1510, 440.], [0, 0, 1]]}
    return cameras


def oblique_crop(before, source, orbit):
    vertices, faces, _, _ = read_mesh(before/"mesh.npz")
    cam = json.loads((before/"camera.json").read_text())["views"]["F"]
    k, e = np.array(cam["intrinsics"]), np.array(cam["world_to_camera"])
    xy, z = project(vertices, k, e)
    depth = rasterize(xy.astype(np.float32), faces, *cam["frame_size_wh"], z.astype(np.float32))[3]
    transform = np.array(cam["frame_from_native"])
    p = np.array(source["landmarks68_native"])[27:42] @ transform[:2, :2].T+transform[:2, 2]
    x, y = np.rint(p).astype(int).T
    valid = (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
    d = depth[y.clip(0, depth.shape[0]-1), x.clip(0, depth.shape[1]-1)]
    valid &= np.isfinite(d)
    if not valid.any():
        raise ValueError("No visible front eye/nose points for the orbit comparison")
    xyz = (np.c_[p[valid], np.ones(valid.sum())] @ np.linalg.inv(k).T)*d[valid, None]
    inv = np.linalg.inv(e)
    seen = project(xyz@inv[:3, :3].T+inv[:3, 3], np.array(orbit["intrinsics"]), np.array(orbit["world_to_camera"]))[0]
    pad = max(18, round(.35*np.ptp(seen, axis=0).max()))
    lo, hi = np.floor(seen.min(0)).astype(int)-pad, np.ceil(seen.max(0)).astype(int)+pad
    return np.s_[max(0, lo[1]):hi[1]+1, max(0, lo[0]):hi[0]+1]


def crease_errors(reference, images, area):
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    strength = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    high = max(12., float(np.percentile(strength[area], 80)))
    def edges(im):
        mono = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(cv2.GaussianBlur(mono, (0, 0), .85), .40*high, high, L2gradient=True) > 0
    target = edges(reference)
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 5)
    records = []
    for im in images:
        found = edges(im)
        reverse = cv2.distanceTransform((~found).astype(np.uint8), cv2.DIST_L2, 5)
        records.append({"render_edges_unmatched_by_3px": int((area & found & (distance > 3)).sum()),
                        "photo_edges_missed_by_3px": int((area & target & (reverse > 3)).sum())})
    return records


def audit(before, after, inputs):
    extras = orbit_views(before)
    old, new = render_views(before, extras), render_views(after, extras)
    sources = json.loads((inputs/"sources.json").read_text())["views"]
    panels, measurements = [], {}
    for v in VIEWS:
        photo_path = inputs/"photos"/f"{v}_img_cross.jpg"
        size = old[v][0].shape[1::-1]
        with Image.open(photo_path) as im:
            photo = cv2.resize(np.asarray(im.convert("RGB")), size, interpolation=cv2.INTER_AREA)
        p = (np.array(sources[v]["landmarks68_native"])+.5)*size/np.array(sources[v]["native_wh"])-.5
        eyes = [36, 42] if v == "F" else [42 if v == "L" else 36]
        groups = [("eye_"+str(i), p[i:i+6]) for i in eyes] + [("nose", p[29:36])]
        span = np.mean([np.linalg.norm(p[i+3]-p[i]) for i in eyes])
        measurements[v] = {}
        for key, pts in groups:
            hull = cv2.convexHull(np.rint(pts*16).astype(np.int32))
            outer = cv2.fillConvexPoly(np.ones(photo.shape[:2], np.uint8), hull, 0, shift=4)
            region = (cv2.distanceTransform(outer, cv2.DIST_L2, 5) <= .22*span) & old[v][1] & new[v][1]
            measurements[v][key] = compare(photo, [old[v][0], new[v][0]], region)
            measurements[v][key]["edge_check_before_after"] = crease_errors(photo, [old[v][0], new[v][0]], region)
            x, y, w, h = cv2.boundingRect(region.astype(np.uint8))
            pad = round(span*.32)
            rect = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
            panels.append((v+" / "+key, [a[rect] for a in (old[v][0], new[v][0], photo)]))
    save_panels(panels, after/"eye_nose_comparison.jpg", ("Before", "After", "Cross photograph"))
    orbit_rows = []
    for name in extras:
        x, y, w, h = cv2.boundingRect((old[name][1] | new[name][1]).astype(np.uint8))
        rect = np.s_[max(0, y-6):y+h+6, max(0, x-6):x+w+6]
        if name == "Oblique":
            rect = oblique_crop(before, sources["F"], extras[name])
        orbit_rows.append((name, [old[name][0][rect], new[name][0][rect]]))
    save_panels(orbit_rows, after/"orbit_comparison.jpg", ("Before", "After"))
    write_json(after/"eye_nose_validation.json", {"method": "same photograph pixels visible in both meshes; RGB range 0-255",
                                                  "baseline_sha256": {k: digest(before/k) for k in ("head.png", "mesh.npz", "camera.json")},
                                                  "views": measurements})
    for v, regions in measurements.items():
        print(v, {k: {"rgb": np.round(r["rgb_mae"], 2).tolist(), "corr": np.round(r["detail_correlation"], 3).tolist()}
                  for k, r in regions.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "inputs"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    audit(a.before, a.after, a.inputs)
