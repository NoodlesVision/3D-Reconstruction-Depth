"""Reproduce the case-9 lower-nose correction in the frontal camera frame."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from face_refinement_quality import validate_local_geometry
from texture_head_case9 import rasterize


def _smooth(value):
    value = np.clip(value, 0, 1)
    return value*value*(3-2*value)


def nose_falloff(pixels, falloff):
    """Apply the tested nose influence in the 602×896 frontal image space."""
    x, y = pixels.T
    if falloff == "box":
        return (_smooth((x-244)/19)*_smooth((387-x)/15)
                * _smooth((y-551)/33)*_smooth((660-y)/27))
    radius = np.hypot((x-316.5)/111., (y-591.)/70.)
    t = np.clip((1-radius)/.86, 0, 1)
    return t**3*(t*(6*t-15)+10)


def _front_pixels(points, intrinsics, pose):
    camera_points = points @ pose[:3, :3].T + pose[:3, 3]
    projected = camera_points @ intrinsics.T
    return projected[:, :2]/projected[:, 2:], camera_points


def _read_depth_at_vertices(depth, pixels):
    blocks = []
    for start in range(0, len(pixels), 16000):
        x, y = np.ascontiguousarray(pixels[start:start+16000].astype(np.float32).T)
        blocks.append(cv2.remap(depth, x[None], y[None], cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))[0])
    return np.concatenate(blocks)


def _verify_local_geometry(vertices, refined, faces, protected):
    # Faces outside the swept bounding box cannot intersect a changed face
    # either before or after the correction.
    a, b = vertices[faces], refined[faces]
    lower = np.minimum(a.min(axis=1), b.min(axis=1))
    upper = np.maximum(a.max(axis=1), b.max(axis=1))
    changed = np.any((~protected)[faces], axis=1)
    if not changed.any():
        raise ValueError("No visible nose vertices in the source frontal camera")
    margin = np.ptp(vertices, axis=0).max()*1e-8
    eligible = np.all((lower <= upper[changed].max(axis=0)+margin)
                      & (upper >= lower[changed].min(axis=0)-margin), axis=1)
    checks = validate_local_geometry(vertices, refined, faces[eligible], protected)
    checks["swept_bounding_box_candidates"] = int(eligible.sum())
    return checks


def refine_nose(vertices, faces, front, crown_faces, *, falloff="ellipse"):
    """Return corrected world XYZ and geometric checks for the supplied mesh."""
    width, height = front["frame_size_wh"]
    if (width, height) != (602, 896):
        raise ValueError("Expected the case-9 602×896 frontal camera frame")
    intrinsics = np.asarray(front["intrinsics"])
    pose = np.asarray(front["world_to_camera"])
    pixels, local = _front_pixels(vertices, intrinsics, pose)
    z = local[:, 2]
    ids, _, _, depth, _ = rasterize(pixels.astype(np.float32), faces, width, height, z.astype(np.float32))
    front_surface = _read_depth_at_vertices(depth, pixels)
    source_visibility = np.where(np.isfinite(front_surface),
                                 _smooth((.013 - np.abs(z-front_surface))/.009), 0)
    blend = nose_falloff(pixels, falloff) * source_visibility
    protected = blend <= 0
    if np.any(blend[faces[crown_faces]]):
        raise ValueError("A vertex from the crown enters the nose correction")
    ray_world = local/z[:,None] @ np.linalg.inv(pose)[:3, :3].T
    refined = vertices - .008*blend[:, None]*ray_world
    displacement = np.linalg.norm(refined-vertices, axis=1)
    np.testing.assert_array_equal(refined[protected], vertices[protected])
    refined_pixels, refined_local = _front_pixels(refined, intrinsics, pose)
    np.testing.assert_allclose(refined_pixels, pixels, atol=2e-10, rtol=0)
    new_ids, _, _, _, _ = rasterize(refined_pixels.astype(np.float32), faces, width, height,
                                   refined_local[:,2].astype(np.float32))
    np.testing.assert_array_equal(new_ids >= 0, ids >= 0)
    audit = _verify_local_geometry(vertices, refined, faces, protected)
    if not audit["accepted"] or audit["counts"]["moved_unprotected_boundary_vertices"] or displacement.max() > .012:
        raise ValueError("The nasal correction exceeded geometric quality limits")
    report = {
        "method": "Tapered relative-depth correction along frontal camera rays",
        "falloff": falloff,
        "maximum_requested_z_correction": .008,
        "maximum_vertex_displacement_relative_depth_units": float(displacement.max()),
        "moved_vertices": int(np.count_nonzero(displacement)),
        "exact_frontal_projection_preserved": True,
        "protected_crown_and_open_boundary": True,
        "local_geometry_checks": audit,
    }
    return refined, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--falloff", choices=("ellipse", "box"), default="ellipse")
    args = parser.parse_args()
    cv2.setNumThreads(3)
    source_camera = args.input / "camera.json"
    camera = json.loads(source_camera.read_text(encoding="utf-8"))["views"]["F"]
    with np.load(args.input/"mesh.npz", allow_pickle=False) as source:
        mesh = dict(source)
    mesh["vertices"], report = refine_nose(mesh["vertices"], mesh["faces"], camera,
                                         mesh["crown_face_mask"], falloff=args.falloff)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/"mesh.npz", **mesh)
    shutil.copyfile(source_camera, args.output/"camera.json")
    (args.output/"nose_geometry_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
