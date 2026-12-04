"""Render the measured face in capture cameras and matched orbit views."""

import json

import numpy as np
from PIL import Image

from audit_head_fusion import filtered_render, mip_chain, screen_surface
from texture_head_case9 import read_mesh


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
        opened = crown in ("open_trim", "open_curve", "original_edge")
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
